import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'
import SelfEvolutionPage from './SelfEvolutionPage'
import { findNavItem } from '../shell/navigation'
import {
  changeKey,
  checksSummary,
  coverageText,
  historyTitle,
  historyTone,
  modelLabel,
  money,
  openChecks,
  phaseStates,
  relativeTime,
  rungModel,
  rungTitle,
  splitDecisions,
  stayTone,
  verdictSegments,
  type RSICheck,
  type RSIDecisionEvidence,
} from './selfEvolutionSupport'
import { shadowDraftError } from './SelfEvolutionParts'

vi.mock('../contexts/AuthContext', () => ({
  useAuthUser: () => ({
    role: 'admin',
    permissions: ['config.read', 'config.write', 'config.deploy'],
  }),
}))

vi.mock('../contexts/ReadonlyContext', () => ({
  useReadonly: () => ({ isReadonly: false }),
}))

const decision: RSIDecisionEvidence = {
  name: 'implement',
  rung: 2,
  starts_on: 'claude-sonnet-5.5 · high effort',
  answers: 14,
  graded: 12,
  good_fit: 2,
  overprovisioned: 0,
  underpowered: 9,
  failed: 1,
  needed: 8,
  move: 'up',
  reason: 'Starts a rung higher.',
}

const check = (state: RSICheck['state'], name = 'implement'): RSICheck => ({
  change: `chg-${name}`,
  decision: name,
  move: 'up',
  from_rung: 1,
  to_rung: 2,
  at: '2026-12-21T05:00:00Z',
  state,
  summary: '',
})

describe('SelfEvolutionPage', () => {
  it('registers the Self-Evolution route in sidebar navigation', () => {
    const match = findNavItem('/routing/self-evolution')
    expect(match?.item.id).toBe('self-evolution')
    expect(match?.group.id).toBe('routing')
  })

  it('renders cleanly on initial SSR/loading pass', () => {
    const html = renderToStaticMarkup(
      <MemoryRouter>
        <SelfEvolutionPage />
      </MemoryRouter>,
    )
    expect(html.length).toBeGreaterThan(0)
  })

  it('splits graded answers into the bar’s segments', () => {
    expect(verdictSegments(decision).map((segment) => [segment.key, segment.count])).toEqual([
      ['good_fit', 2],
      ['underpowered', 9],
      ['failed', 1],
    ])
    expect(verdictSegments(decision)[1].share).toBeCloseTo(0.75)
  })

  it('marks each run phase as done, current or still to come', () => {
    expect(phaseStates('weighing')).toEqual(['done', 'current', 'upcoming'])
    expect(phaseStates(undefined)).toEqual(['upcoming', 'upcoming', 'upcoming'])
  })

  it('counts only the checks still in progress', () => {
    const checks = [check('waiting'), check('holding', 'plan'), check('passed', 'quick')]
    expect(openChecks(checks).map((item) => item.decision)).toEqual(['implement', 'plan'])
    expect(checksSummary(checks)).toBe('1 waiting, 1 holding')
    expect(checksSummary([check('worse'), check('kept')])).toBe('1 worse')
    expect(checksSummary(undefined)).toBe('')
  })

  it('words history, coverage and ladder positions without internals', () => {
    expect(historyTitle({ at: '', event: 'accepted', decision: 'implement' })).toBe(
      'Accepted: implement',
    )
    expect(historyTitle({ at: '', event: 'proposed', changes: 2 })).toBe('Run: 2 changes proposed')
    expect(historyTitle({ at: '', event: 'check', decision: 'plan', state: 'worse' })).toBe(
      'Check: plan revert proposed',
    )
    expect(historyTitle({ at: '', event: 'not_enough_evidence' })).toBe(
      'Run: not enough graded answers',
    )
    expect(historyTone({ at: '', event: 'check', state: 'holding' })).toBe('success')
    expect(historyTone({ at: '', event: 'check', state: 'worse' })).toBe('warning')
    expect(coverageText(decision)).toBe('12 of 8')
    expect(coverageText({ ...decision, answers: 0, graded: 0 })).toBe('No answers')
    expect(stayTone('good_fit')).toBe('success')
    expect(stayTone('held')).toBe('warning')
    expect(rungTitle(1, 3)).toBe('Rung 2 of 3')
    expect(rungTitle(0, undefined)).toBe('Rung 1')
    expect(rungTitle(undefined, 3)).toBe('')
    expect(rungModel('Qwen/Qwen3.6-35B-A3B +1')).toBe('Qwen/Qwen3.6-35B-A3B')
    expect(modelLabel('gateway/vllm-sr/auto')).toBe('vllm-sr/auto')
    expect(money(0.42)).toBe('$0.42')
    expect(relativeTime('2026-12-21T05:00:00Z', Date.parse('2026-12-21T05:10:00Z'))).toBe(
      '10 min ago',
    )
  })

  it('keys a revert apart from the move it undoes', () => {
    expect(changeKey({ name: 'plan' })).toBe('plan')
    expect(changeKey({ key: 'revert:plan', name: 'plan' })).toBe('revert:plan')
    const { moving, staying } = splitDecisions({
      status: 'proposed',
      summary: '',
      decisions: [decision, { ...decision, name: 'quick', move: null }],
    })
    expect(moving.map((item) => item.name)).toEqual(['implement'])
    expect(staying.map((item) => item.name)).toEqual(['quick'])
  })

  it('asks for a sample rate and a daily cap before shadow answers go on', () => {
    expect(shadowDraftError({ enabled: true, rate: '10', cap: '2' })).toBeUndefined()
    expect(shadowDraftError({ enabled: true, rate: '0', cap: '2' })).toBe(
      'Choose a rate from 1 to 100%.',
    )
    expect(shadowDraftError({ enabled: true, rate: '10', cap: '' })).toBe(
      'Set a daily cap above zero.',
    )
  })
})
