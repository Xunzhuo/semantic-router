import type { Page, Route } from '@playwright/test'

import { mockAuthenticatedAppShell } from './auth'

// The Self-Evolution page's API, mocked with what the engine returns for Software Engineering on two mock
// sources: a three-rung ladder, 40 answers of which 36 graded, implement falling short and plan more than
// needed. Each scenario is a state of the page; the routes keep it as runs, decisions and shadow changes
// would.

const reply = (route: Route, data: unknown, status = 200) =>
  route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(data) })

const minutesAgo = (minutes: number) => new Date(Date.now() - minutes * 60_000).toISOString()

export const goals = [
  {
    id: 'balanced',
    title: 'Balanced',
    summary: 'Moves a decision up or down when its graded answers clearly ask for it.',
  },
  {
    id: 'quality_first',
    title: 'Quality first',
    summary: 'Moves up sooner, and down only when answers are clearly more than needed.',
  },
  {
    id: 'cost_saver',
    title: 'Cost saver',
    summary: 'Moves down sooner, and up only when answers clearly fall short.',
  },
]

const ladder = [
  { rung: 0, label: 'google/gemma-4-E4B-it', models: [] },
  { rung: 1, label: 'Qwen/Qwen3.6-35B-A3B +1', models: [] },
  { rung: 2, label: 'Qwen/Qwen3.8-27B', models: [] },
]

const tally = (good: number, more: number, under: number, failed: number) => ({
  graded: good + more + under + failed,
  good_fit: good,
  overprovisioned: more,
  underpowered: under,
  failed,
})

const implement = {
  name: 'implement',
  description: 'Implementation',
  rung: 1,
  starts_on: 'vllm-sr/auto +1',
  answers: 9,
  ...tally(1, 0, 8, 0),
  needed: 8,
  missing: 0,
  move: 'up',
  to_rung: 2,
  ends_on: 'Qwen/Qwen3.8-27B',
  state: 'move',
  basis: 'graded',
  rate: 8 / 9,
  lower_bound: 0.565,
  threshold: 0.25,
  reason: 'Starts a rung higher.',
  detail:
    "8 of 9 graded answers fell short (89%; at least 57% at 95% confidence, against Balanced's 25%).",
}

const plan = {
  name: 'plan',
  description: 'Planning and design',
  rung: 1,
  starts_on: 'vllm-sr/auto',
  answers: 15,
  ...tally(3, 10, 0, 0),
  needed: 8,
  missing: 0,
  move: 'down',
  to_rung: 0,
  ends_on: 'google/gemma-4-E4B-it',
  state: 'move',
  basis: 'both',
  rate: 10 / 13,
  lower_bound: 0.497,
  threshold: 0.35,
  reason: 'Starts a rung lower.',
  detail:
    "10 of 13 graded answers were more than needed (77%; at least 50% at 95% confidence, against Balanced's 35%); on the rung below, 13 of 13 shadow answers to the same requests were good (at most 23% fall short at 95% confidence, under Balanced's 25%).",
  shadow: {
    rung: 0,
    models: ['local-vllm/google/gemma-4-E4B-it'],
    ...tally(13, 0, 0, 0),
    short_low: 0,
    short_high: 0.228,
  },
}

const staying = [
  {
    name: 'quick-free',
    description: 'Quick questions, on the free level',
    rung: 0,
    starts_on: 'google/gemma-4-E4B-it +1',
    answers: 12,
    ...tally(2, 10, 0, 0),
    needed: 8,
    move: null,
    state: 'lowest',
    reason: 'Already on the lowest rung: 10 of 12 were more than needed.',
  },
  {
    name: 'review',
    description: 'Reviews and judgement',
    rung: 1,
    starts_on: 'vllm-sr/auto',
    answers: 4,
    ...tally(2, 0, 1, 0),
    needed: 8,
    missing: 5,
    move: null,
    state: 'too_few',
    reason: 'Needs 5 more graded answers (3 of 8).',
  },
  ...[
    ['titles', 'Session titles, on the free level', 0],
    ['housekeeping', 'Compactions, on the fast level', 1],
    ['plan-hard', 'Hard planning and design', 1],
    ['review-hard', 'Hard reviews and judgement', 1],
    ['implement-hard', 'Hard implementation', 1],
    ['pictures', 'Instructions with pictures', 1],
    ['quick', 'Quick questions', 1],
  ].map(([name, description, rung]) => ({
    name,
    description,
    rung,
    starts_on: '',
    answers: 0,
    ...tally(0, 0, 0, 0),
    needed: 8,
    missing: 8,
    move: null,
    state: 'no_answers',
    reason: 'No answers yet.',
  })),
]

const changes = [
  {
    decision: 'implement',
    kind: 'move',
    move: 'up',
    from_rung: 1,
    to_rung: 2,
    from: [{ model: 'gateway/vllm-sr/auto' }, { model: 'local-vllm/Qwen/Qwen3.8-27B' }],
    to: [{ model: 'local-vllm/Qwen/Qwen3.8-27B' }],
    basis: 'graded',
    no_reading_start: {
      from: { decision: 'implement', model: 'gateway/vllm-sr/auto' },
      to: { decision: 'implement', model: 'local-vllm/Qwen/Qwen3.8-27B' },
    },
    shadow: {
      from: ['local-vllm/Qwen/Qwen3.6-35B-A3B'],
      to: ['local-vllm/Qwen/Qwen3.6-35B-A3B'],
    },
  },
  {
    decision: 'plan',
    kind: 'move',
    move: 'down',
    from_rung: 1,
    to_rung: 0,
    from: [{ model: 'gateway/vllm-sr/auto' }],
    to: [{ model: 'local-vllm/google/gemma-4-E4B-it' }],
    basis: 'both',
    shadow: { from: ['local-vllm/google/gemma-4-E4B-it'], to: [] },
  },
]

const runResult = {
  status: 'proposed',
  summary: 'Implement starts a rung higher; plan starts a rung lower.',
  goal: { id: 'balanced', title: 'Balanced', up_at: 0.25, down_at: 0.35, min_answers: 8 },
  recipe: { name: 'software-engineering', decisions: 21 },
  evidence: { records: 40, graded: 36, shadow_graded: 13 },
  ladder,
  decisions: [implement, plan, ...staying],
  changes,
  checks: [],
  others: { moving: 8, off_ladder: 0 },
}

const shadowOn = {
  enabled: true,
  sample_rate: 0.1,
  daily_cap: 2,
  currency: 'USD',
  spent_today: 0.42,
  answers_today: 31,
  refused_today: 0,
  graded: 13,
  plan: [
    { decision: 'implement', rung: 0, model: 'local-vllm/google/gemma-4-E4B-it' },
    { decision: 'plan', rung: 0, model: 'local-vllm/google/gemma-4-E4B-it' },
    { decision: 'review', rung: 0, model: 'local-vllm/google/gemma-4-E4B-it' },
  ],
  available: true,
}

const shadowOff = {
  ...shadowOn,
  enabled: false,
  daily_cap: null,
  spent_today: null,
  answers_today: null,
  graded: 0,
}

const planRevert = {
  key: 'revert:plan',
  name: 'plan',
  description: 'Planning and design',
  rung: 0,
  starts_on: 'google/gemma-4-E4B-it',
  answers: 8,
  ...tally(1, 0, 6, 1),
  needed: 8,
  move: 'up',
  to_rung: 1,
  ends_on: 'vllm-sr/auto',
  state: 'revert',
  basis: 'check',
  reason: 'Its answers got worse after the move.',
  detail:
    'Worse: 7 of 8 fell short after the move, against 0 of 13 before (at least 45 points more at 95% confidence).',
}

const checks = [
  {
    change: 'chg-implement',
    decision: 'implement',
    move: 'up',
    from_rung: 1,
    to_rung: 2,
    at: minutesAgo(18),
    state: 'holding',
    needed: 8,
    graded: 9,
    look: 1,
    looks: 3,
    summary:
      'Holding: 0 of 8 fell short after the move, against 8 of 9 before. Next look at 16 answers.',
  },
  {
    change: 'chg-plan',
    decision: 'plan',
    move: 'down',
    from_rung: 1,
    to_rung: 0,
    at: minutesAgo(18),
    state: 'worse',
    needed: 8,
    graded: 8,
    look: 1,
    looks: 3,
    summary: planRevert.detail,
  },
]

const history = [
  {
    at: minutesAgo(2),
    event: 'check',
    decision: 'plan',
    state: 'worse',
    summary: `${planRevert.detail} A revert is proposed.`,
  },
  { at: minutesAgo(4), event: 'check', decision: 'implement', state: 'holding', summary: checks[0].summary },
  {
    at: minutesAgo(12),
    event: 'check',
    decision: 'implement',
    state: 'waiting',
    summary: 'Waiting for 5 more graded answers (3 of 8).',
  },
  { at: minutesAgo(18), event: 'accepted', decision: 'plan', summary: 'plan starts a rung lower.' },
  {
    at: minutesAgo(18),
    event: 'accepted',
    decision: 'implement',
    summary: 'implement starts a rung higher.',
  },
  {
    at: minutesAgo(20),
    event: 'proposed',
    goal: 'balanced',
    changes: 2,
    summary: runResult.summary,
  },
  {
    at: minutesAgo(26),
    event: 'shadow_on',
    summary: '10% of 3 decisions’ requests on the rung below, up to $2.00 a day.',
  },
  {
    at: minutesAgo(70),
    event: 'not_enough_evidence',
    goal: 'balanced',
    summary: 'Not enough graded answers yet: 12 graded across 13 decisions.',
  },
]

export type SelfEvolutionScenario = 'empty' | 'idle' | 'result' | 'history' | 'engine-missing'

export function selfEvolutionState(scenario: SelfEvolutionScenario) {
  const base = {
    engine: { ready: true } as { ready: boolean; message?: string },
    recipe: { name: 'software-engineering', title: 'Software Engineering', decisions: 21 },
    run: { state: 'idle' } as Record<string, unknown>,
    proposal: undefined as Record<string, unknown> | undefined,
    evaluation: {
      at: minutesAgo(0),
      evidence: { records: 40, graded: 36, shadow_graded: 0 },
      checks: [] as unknown[],
      tunable: 13,
    },
    evaluating: false,
    shadow: shadowOff as Record<string, unknown>,
    history: [] as Record<string, unknown>[],
    goals,
    readonly: false,
  }
  switch (scenario) {
    case 'engine-missing':
      return {
        ...base,
        engine: {
          ready: false,
          message:
            'The Self-Evolution engine needs the Python package numpy, which the Dashboard’s Python doesn’t have. Install it with pip install "recipe-lab[rsi-live]".',
        },
      }
    case 'empty':
      return { ...base, evaluation: { ...base.evaluation, evidence: { records: 40, graded: 0 } } }
    case 'idle':
      return base
    case 'result':
      return {
        ...base,
        shadow: shadowOn,
        evaluation: { ...base.evaluation, evidence: runResult.evidence },
        proposal: { id: 'rsi-run-1', created_at: minutesAgo(1), goal: 'balanced', result: runResult },
        history: history.slice(5, 8).map((entry) =>
          entry.event === 'proposed' ? { ...entry, at: minutesAgo(1) } : entry,
        ),
      }
    case 'history':
      return {
        ...base,
        shadow: shadowOn,
        evaluation: { ...base.evaluation, evidence: { records: 66, graded: 61 }, checks },
        proposal: {
          id: 'rsi-run-1',
          created_at: minutesAgo(20),
          goal: 'balanced',
          result: {
            ...runResult,
            decisions: [implement, plan, planRevert, ...staying],
            changes: [
              ...changes,
              {
                key: 'revert:plan',
                decision: 'plan',
                kind: 'revert',
                move: 'up',
                from_rung: 0,
                to_rung: 1,
                from: [{ model: 'local-vllm/google/gemma-4-E4B-it' }],
                to: [{ model: 'gateway/vllm-sr/auto' }],
                basis: 'check',
                reverts: 'chg-plan',
              },
            ],
          },
          states: {
            implement: { state: 'accepted', at: minutesAgo(18) },
            plan: { state: 'accepted', at: minutesAgo(18) },
            'revert:plan': { state: 'proposed' },
          },
        },
        history,
      }
  }
}

export async function mockSelfEvolution(page: Page, scenario: SelfEvolutionScenario) {
  await mockAuthenticatedAppShell(page)
  const state = selfEvolutionState(scenario)
  const calls = {
    run: [] as unknown[],
    accept: [] as unknown[],
    reject: [] as unknown[],
    shadow: [] as unknown[],
  }
  let polls = 0
  await page.route('**/api/rsi/status', (route) => {
    if (state.run.state === 'running' && ++polls >= 3) {
      state.run = { state: 'done', goal: 'quality_first', records: 40 }
      state.proposal = {
        id: 'rsi-run-2',
        created_at: new Date().toISOString(),
        goal: 'quality_first',
        result: runResult,
      }
      state.history = [
        {
          at: new Date().toISOString(),
          event: 'proposed',
          goal: 'quality_first',
          changes: 2,
          summary: runResult.summary,
        },
        ...state.history,
      ]
    }
    return reply(route, state)
  })
  await page.route('**/api/rsi/run', (route) => {
    calls.run.push(route.request().postDataJSON())
    state.run = {
      state: 'running',
      phase: 'weighing',
      goal: 'quality_first',
      started_at: new Date().toISOString(),
      records: 40,
    }
    return reply(route, { run: state.run }, 202)
  })
  for (const decision of ['accept', 'reject'] as const) {
    await page.route(`**/api/rsi/${decision}`, (route) => {
      const body = route.request().postDataJSON() as { id: string; decisions?: string[] }
      calls[decision].push(body)
      const proposal = state.proposal as
        | { states?: Record<string, { state: string; at?: string }>; result: typeof runResult }
        | undefined
      if (proposal) {
        const keys =
          body.decisions ??
          proposal.result.changes.map(
            (change) => (change as { key?: string }).key ?? change.decision,
          )
        proposal.states = { ...proposal.states }
        for (const key of keys) {
          if ((proposal.states[key]?.state ?? 'proposed') !== 'proposed') continue
          proposal.states[key] = {
            state: decision === 'accept' ? 'accepted' : 'rejected',
            at: new Date().toISOString(),
          }
        }
      }
      return reply(route, { status: decision === 'accept' ? 'success' : 'rejected' })
    })
  }
  await page.route('**/api/rsi/shadow', (route) => {
    const body = route.request().postDataJSON() as {
      enabled: boolean
      sample_rate: number
      daily_cap: number
    }
    calls.shadow.push(body)
    state.shadow = body.enabled
      ? { ...shadowOn, sample_rate: body.sample_rate, daily_cap: body.daily_cap, spent_today: 0 }
      : shadowOff
    return reply(route, { status: 'success' })
  })
  return calls
}

export async function gotoSelfEvolution(page: Page) {
  await page.goto('/routing/self-evolution')
  await page.getByRole('heading', { name: 'Self-Evolution' }).waitFor({ timeout: 30_000 })
}
