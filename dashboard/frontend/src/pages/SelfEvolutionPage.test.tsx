import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import SelfEvolutionPage from './SelfEvolutionPage'
import { findNavItem } from '../shell/navigation'
import {
  historyTitle,
  phaseStates,
  relativeTime,
  rungTitle,
  verdictSegments,
  type RSIDecisionEvidence,
} from './selfEvolutionSupport'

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
  move: 'up',
  reason: '10 of 12 graded answers were underpowered or failed.',
}

describe('SelfEvolutionPage', () => {
  it('registers the Self-Evolution route in sidebar navigation', () => {
    const match = findNavItem('/routing/self-evolution')
    expect(match?.item.id).toBe('self-evolution')
    expect(match?.group.id).toBe('routing')
  })

  it('renders cleanly on initial SSR/loading pass', () => {
    const html = renderToStaticMarkup(<SelfEvolutionPage />)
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

  it('words history and ladder positions without internals', () => {
    expect(historyTitle({ at: '', event: 'accepted', changes: 1 })).toBe('Accepted 1 change')
    expect(historyTitle({ at: '', event: 'not_enough_evidence' })).toBe('Not enough graded answers')
    expect(rungTitle(1, 3)).toBe('Rung 2 of 3')
    expect(rungTitle(0, undefined)).toBe('Rung 1')
    expect(rungTitle(undefined, 3)).toBe('')
    expect(relativeTime('2026-12-21T05:00:00Z', Date.parse('2026-12-21T05:10:00Z'))).toBe(
      '10 min ago',
    )
  })
})
