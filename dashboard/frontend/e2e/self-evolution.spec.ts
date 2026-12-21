import { expect, test, type Page, type Route } from '@playwright/test'
import { mockAuthenticatedAppShell } from './support/auth'

const reply = (route: Route, data: unknown, status = 200) =>
  route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(data) })

const goals = [
  {
    id: 'balanced',
    title: 'Balanced',
    summary: 'Moves a decision when its graded answers clearly ask for it.',
  },
  { id: 'quality_first', title: 'Quality first', summary: 'Moves up sooner.' },
  { id: 'cost_saver', title: 'Cost saver', summary: 'Moves down sooner.' },
]

const proposal = {
  id: 'rsi-abc123',
  created_at: new Date().toISOString(),
  goal: 'quality_first',
  result: {
    status: 'proposed',
    summary: 'Implement starts a rung higher.',
    evidence: { records: 40, graded: 39 },
    ladder: [
      { rung: 0, label: 'google/gemma-4-E4B-it', models: [] },
      { rung: 1, label: 'Qwen/Qwen3.6-35B-A3B +1', models: [] },
      { rung: 2, label: 'Qwen/Qwen3.8-27B', models: [] },
    ],
    decisions: [
      {
        name: 'implement',
        description: 'Implementation, on the general level',
        rung: 1,
        starts_on: 'vllm-sr/auto +1',
        ends_on: 'Qwen/Qwen3.8-27B',
        answers: 12,
        graded: 12,
        good_fit: 2,
        overprovisioned: 0,
        underpowered: 9,
        failed: 1,
        move: 'up',
        to_rung: 2,
        reason:
          '10 of 12 graded answers were underpowered or failed (83%; at least 55% at 95% confidence).',
      },
      {
        name: 'plan',
        rung: 1,
        starts_on: 'vllm-sr/auto +1',
        answers: 12,
        graded: 12,
        good_fit: 11,
        overprovisioned: 1,
        underpowered: 0,
        failed: 0,
        move: null,
        reason: '11 of 12 graded answers were a good fit.',
      },
    ],
    changes: [{ decision: 'implement', move: 'up', from_rung: 1, to_rung: 2, from: [], to: [] }],
  },
}

async function mockSelfEvolution(page: Page, engine = { ready: true }) {
  await mockAuthenticatedAppShell(page)
  const state = {
    engine,
    recipe: { name: 'software-engineering', title: 'Software Engineering', decisions: 21 },
    run: { state: 'idle' } as Record<string, unknown>,
    proposal: undefined as
      | (typeof proposal & { decided?: string; decided_at?: string })
      | undefined,
    history: [] as Record<string, unknown>[],
    goals,
    readonly: false,
  }
  const calls = { run: [] as unknown[], accept: [] as unknown[], reject: [] as unknown[] }
  let polls = 0
  await page.route('**/api/rsi/status', (route) => {
    if (state.run.state === 'running' && ++polls >= 3) {
      state.run = { state: 'done', goal: 'quality_first', records: 40 }
      state.proposal = { ...proposal }
      state.history = [
        {
          at: proposal.created_at,
          event: 'proposed',
          goal: 'quality_first',
          changes: 1,
          summary: proposal.result.summary,
        },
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
      calls[decision].push(route.request().postDataJSON())
      if (state.proposal) {
        state.proposal = {
          ...state.proposal,
          decided: decision === 'accept' ? 'accepted' : 'rejected',
          decided_at: new Date().toISOString(),
        }
      }
      return reply(route, { status: decision === 'accept' ? 'success' : 'rejected' })
    })
  }
  return calls
}

async function gotoSelfEvolution(page: Page) {
  await page.goto('/routing/self-evolution')
  await expect(page.getByRole('heading', { name: 'Self-Evolution' })).toBeVisible({
    timeout: 30_000,
  })
}

test.describe('Self-Evolution', () => {
  test('explains a missing engine in one sentence and keeps internals out of the page', async ({
    page,
  }) => {
    await mockSelfEvolution(page, {
      ready: false,
      message:
        'The Self-Evolution engine needs the Python package numpy, which the Dashboard’s Python doesn’t have. Install it with pip install "recipe-lab[rsi-live]".',
    } as never)
    await gotoSelfEvolution(page)
    await expect(page.getByTestId('rsi-engine')).toContainText('Python package numpy')
    await expect(page.getByTestId('rsi-run')).toBeDisabled()
    for (const internal of ['Traceback', 'Workdir', 'PID', 'intent.yaml', 'ledger']) {
      await expect(page.getByText(internal)).toHaveCount(0)
    }
  })

  test('runs with the chosen goal, shows progress and the evidence, and accepts the proposal', async ({
    page,
  }) => {
    const calls = await mockSelfEvolution(page)
    await gotoSelfEvolution(page)
    await expect(page.getByTestId('rsi-form')).toContainText('Software Engineering')
    await page.getByRole('radio', { name: /Quality first/ }).click()
    await page.getByTestId('rsi-run').click()
    await expect(page.getByTestId('rsi-running')).toContainText('Weighing the graded answers')
    expect(calls.run[0]).toEqual({ goal: 'quality_first', min_answers: 8 })
    const result = page.getByTestId('rsi-result')
    await expect(result).toContainText('Changes proposed', { timeout: 10_000 })
    const change = result.getByTestId('rsi-change-implement')
    await expect(change).toContainText('Starts one rung higher')
    await expect(change).toContainText('Rung 2 of 3vllm-sr/auto +1')
    await expect(change).toContainText('Rung 3 of 3Qwen/Qwen3.8-27B')
    await expect(change).toContainText('9 underpowered')
    await page.getByTestId('rsi-accept').click()
    await expect(page.getByTestId('rsi-decided')).toContainText('Accepted')
    expect(calls.accept[0]).toEqual({ id: 'rsi-abc123' })
  })

  test('rejects a proposal and leaves the recipe as it is', async ({ page }) => {
    const calls = await mockSelfEvolution(page)
    await gotoSelfEvolution(page)
    await page.getByTestId('rsi-run').click()
    await expect(page.getByTestId('rsi-result')).toContainText('Changes proposed', {
      timeout: 10_000,
    })
    await page.getByTestId('rsi-reject').click()
    await expect(page.getByTestId('rsi-decided')).toContainText('Rejected')
    expect(calls.reject[0]).toEqual({ id: 'rsi-abc123' })
    expect(calls.accept).toHaveLength(0)
  })
})
