export interface RSIGoal {
  id: string
  title: string
  summary: string
}

export interface RSIEngine {
  ready: boolean
  message?: string
}

export interface RSIRun {
  state: 'idle' | 'running' | 'done' | 'failed'
  phase?: string
  goal?: string
  started_at?: string
  finished_at?: string
  records?: number
  error?: string
}

export interface RSIModelRef {
  model: string
  reasoning_effort?: string
  use_reasoning?: boolean
}

export interface RSITally {
  graded: number
  good_fit: number
  overprovisioned: number
  underpowered: number
  failed: number
}

/** Why a decision moves or stays, as the engine says. */
export type RSIDecisionState =
  | 'move'
  | 'revert'
  | 'checking'
  | 'too_few'
  | 'no_answers'
  | 'good_fit'
  | 'lowest'
  | 'highest'
  | 'held'
  | 'rejected'
  | 'shadow_short'

/** How a move rests on the evidence: the served answers' grades, shadow answers on the rung below, or both. */
export type RSIBasis = 'graded' | 'shadow' | 'both' | 'check'

export interface RSIDecisionEvidence extends RSITally {
  /** The change's key in a proposal: the decision's name, or revert:<name> for a revert. */
  key?: string
  name: string
  description?: string
  rung: number
  starts_on: string
  since?: string | null
  answers: number
  needed?: number
  missing?: number
  move: 'up' | 'down' | null
  to_rung?: number
  ends_on?: string
  state?: RSIDecisionState
  basis?: RSIBasis
  rate?: number
  lower_bound?: number
  threshold?: number
  reason: string
  detail?: string
  shadow?: RSITally & {
    rung: number
    models: string[]
    short_low: number | null
    short_high: number | null
  }
}

export interface RSIChange {
  key?: string
  decision: string
  kind?: 'move' | 'revert'
  move: 'up' | 'down'
  from_rung: number
  to_rung: number
  from: RSIModelRef[]
  to: RSIModelRef[]
  basis?: RSIBasis
  reverts?: string
  before?: RSITally
  /** The recipe's start for instructions System One can't read, when it moves with the decision. */
  no_reading_start?: {
    from: { decision: string; model?: string }
    to: { decision: string; model?: string }
  }
  /** The decision's shadow answers, which follow its start to the rung below the new one. */
  shadow?: { from: string[]; to: string[] }
}

export type RSICheckState = 'waiting' | 'holding' | 'passed' | 'worse' | 'kept' | 'superseded'

/** The check of an accepted move: the share of answers that fell short after it, against before. */
export interface RSICheck {
  change: string
  decision: string
  move: 'up' | 'down'
  from_rung: number
  to_rung: number
  at: string
  state: RSICheckState
  needed?: number
  graded?: number
  missing?: number
  look?: number
  looks?: number
  before?: RSITally & { rate: number | null }
  after?: RSITally & { rate: number | null }
  difference?: { estimate: number; low: number; high: number }
  summary: string
}

export interface RSIEvidence {
  records: number
  graded: number
  shadow_graded?: number
  since?: string | null
  until?: string | null
}

export interface RSIResult {
  status: 'proposed' | 'no_change' | 'not_enough_evidence' | 'not_tunable'
  summary: string
  goal?: { id: string; title: string; up_at: number; down_at: number; min_answers: number }
  recipe?: { name: string; decisions: number }
  evidence?: RSIEvidence
  ladder?: { rung: number; label: string; models: RSIModelRef[] }[]
  decisions?: RSIDecisionEvidence[]
  changes?: RSIChange[]
  checks?: RSICheck[]
  others?: { moving: number; off_ladder: number }
}

export type RSIChangeState = 'proposed' | 'accepted' | 'rejected' | 'superseded'

export interface RSIProposal {
  id: string
  created_at: string
  goal: string
  result: RSIResult
  invalid?: string
  /** What became of each proposed change, by decision; invalid is why the Router would refuse it. */
  states?: Record<string, { state: RSIChangeState; at?: string; invalid?: string }>
}

/** The latest look at Replay: coverage, the checks after Accept and today's shadow spend. */
export interface RSIEvaluation {
  at: string
  evidence: RSIEvidence
  checks: RSICheck[]
  tunable: number
}

export interface RSIShadow {
  enabled: boolean
  sample_rate: number
  daily_cap: number | null
  currency: string
  spent_today?: number | null
  answers_today?: number | null
  refused_today?: number | null
  graded?: number | null
  plan: { decision: string; rung: number; model: string }[]
  available: boolean
  message?: string
}

export type RSIHistoryEvent =
  | 'proposed'
  | 'no_change'
  | 'not_enough_evidence'
  | 'not_tunable'
  | 'failed'
  | 'accepted'
  | 'rejected'
  | 'check'
  | 'reverted'
  | 'shadow_on'
  | 'shadow_off'
  | 'shadow_changed'

export interface RSIHistoryEntry {
  at: string
  event: RSIHistoryEvent | string
  goal?: string
  summary?: string
  changes?: number
  proposal_id?: string
  decision?: string
  state?: RSICheckState | string
}

export interface RSIStatus {
  engine: RSIEngine
  recipe?: { name: string; title: string; decisions: number }
  run: RSIRun
  proposal?: RSIProposal
  evaluation?: RSIEvaluation
  evaluating?: boolean
  shadow?: RSIShadow
  history: RSIHistoryEntry[]
  goals: RSIGoal[]
  readonly: boolean
}

export const RUN_PHASES: readonly { id: string; label: string }[] = [
  { id: 'reading_replay', label: 'Reading Router Replay' },
  { id: 'weighing', label: 'Weighing the graded answers' },
  { id: 'validating', label: 'Checking the changes with the Router' },
]

/** Each phase as done, current or still to come. */
export function phaseStates(phase: string | undefined): ('done' | 'current' | 'upcoming')[] {
  const current = RUN_PHASES.findIndex((item) => item.id === phase)
  return RUN_PHASES.map((_, index) =>
    current < 0
      ? 'upcoming'
      : index < current
        ? 'done'
        : index === current
          ? 'current'
          : 'upcoming',
  )
}

export const VERDICTS = [
  { key: 'good_fit', label: 'Good fit', className: 'bg-success' },
  { key: 'overprovisioned', label: 'More than needed', className: 'bg-chart-1' },
  { key: 'underpowered', label: 'Underpowered', className: 'bg-warning' },
  { key: 'failed', label: 'Failed', className: 'bg-destructive' },
] as const

/** Graded answers as shares of a bar, in the verdicts' order. */
export function verdictSegments(tally: RSITally) {
  return VERDICTS.map((verdict) => ({
    ...verdict,
    count: tally[verdict.key],
    share: tally.graded ? tally[verdict.key] / tally.graded : 0,
  })).filter((segment) => segment.count > 0)
}

export function percent(value: number | null | undefined): string {
  return value === undefined || value === null ? '—' : `${Math.round(value * 100)}%`
}

/** The page's words for what a run found, when it proposed nothing. */
export const RESULT_TITLES: Record<RSIResult['status'], string> = {
  proposed: 'Changes proposed',
  no_change: 'No change needed',
  not_enough_evidence: 'Not enough graded answers yet',
  not_tunable: 'This recipe can’t be tuned here',
}

export const BASIS_TITLES: Record<RSIBasis, string> = {
  graded: 'Graded',
  shadow: 'Shadow-measured',
  both: 'Graded and shadow-measured',
  check: 'Check after Accept',
}

export const CHECK_TITLES: Record<RSICheckState, string> = {
  waiting: 'Waiting',
  holding: 'Holding',
  passed: 'Passed',
  worse: 'Revert proposed',
  kept: 'Kept',
  superseded: 'Stopped',
}

/** The tone of a check's state, for its badge and dot. */
export function checkTone(state: string | undefined): 'info' | 'success' | 'warning' | 'neutral' {
  switch (state) {
    case 'waiting':
      return 'info'
    case 'holding':
    case 'passed':
      return 'success'
    case 'worse':
      return 'warning'
    default:
      return 'neutral'
  }
}

/** Checks still running: waiting for answers, or holding until their last look. */
export function openChecks(checks: readonly RSICheck[] | undefined): RSICheck[] {
  return (checks ?? []).filter((check) => ['waiting', 'holding', 'worse'].includes(check.state))
}

/** "1 waiting, 1 holding": the checks in progress, by state. */
export function checksSummary(checks: readonly RSICheck[] | undefined): string {
  const counts = new Map<string, number>()
  for (const check of openChecks(checks)) {
    counts.set(check.state, (counts.get(check.state) ?? 0) + 1)
  }
  const words: Record<string, string> = {
    waiting: 'waiting',
    holding: 'holding',
    worse: 'worse',
  }
  return ['waiting', 'holding', 'worse']
    .filter((state) => counts.get(state))
    .map((state) => `${counts.get(state)} ${words[state]}`)
    .join(', ')
}

export function historyTitle(entry: RSIHistoryEntry): string {
  const changes = `${entry.changes ?? 0} ${entry.changes === 1 ? 'change' : 'changes'}`
  switch (entry.event) {
    case 'proposed':
      return `Run: ${changes} proposed`
    case 'accepted':
      return entry.decision ? `Accepted: ${entry.decision}` : `Accepted ${changes}`
    case 'rejected':
      return entry.decision ? `Rejected: ${entry.decision}` : `Rejected ${changes}`
    case 'reverted':
      return entry.decision ? `Reverted: ${entry.decision}` : 'Reverted'
    case 'check':
      return `Check: ${entry.decision ?? ''} ${CHECK_TITLES[entry.state as RSICheckState]?.toLowerCase() ?? entry.state ?? ''}`.trim()
    case 'no_change':
      return 'Run: no change needed'
    case 'not_enough_evidence':
      return 'Run: not enough graded answers'
    case 'not_tunable':
      return 'Run: recipe can’t be tuned'
    case 'failed':
      return 'Run failed'
    case 'shadow_on':
      return 'Shadow answers on'
    case 'shadow_off':
      return 'Shadow answers off'
    case 'shadow_changed':
      return 'Shadow answers changed'
    default:
      return entry.event
  }
}

export type HistoryTone = 'brand' | 'success' | 'warning' | 'danger' | 'info' | 'neutral'

export function historyTone(entry: RSIHistoryEntry): HistoryTone {
  switch (entry.event) {
    case 'proposed':
      return 'brand'
    case 'accepted':
    case 'shadow_on':
      return 'success'
    case 'reverted':
      return 'warning'
    case 'failed':
      return 'danger'
    case 'check':
      return checkTone(entry.state) === 'warning'
        ? 'warning'
        : checkTone(entry.state) === 'success'
          ? 'success'
          : 'info'
    default:
      return 'neutral'
  }
}

export function goalTitle(goals: readonly RSIGoal[], id: string | undefined): string {
  return goals.find((goal) => goal.id === id)?.title ?? id ?? ''
}

/** Where a rung sits on the ladder, counted from 1 at the bottom. */
export function rungTitle(rung: number | undefined, rungs: number | undefined): string {
  if (rung === undefined) return ''
  return rungs ? `Rung ${rung + 1} of ${rungs}` : `Rung ${rung + 1}`
}

/** A model's name without the connection a setup prefixes it with (gateway/vllm-sr/auto: vllm-sr/auto). */
export function modelLabel(name: string): string {
  const parts = name.split('/')
  return parts.length > 2 ? parts.slice(1).join('/') : name
}

/** A rung's label without the count of models that share it. */
export function rungModel(label: string): string {
  return label.replace(/ \+\d+$/, '')
}

/** What a decision has against what a move needs, in words: "3 of 8 graded". */
export function coverageText(decision: RSIDecisionEvidence): string {
  const needed = decision.needed ?? 0
  if (!decision.answers && !decision.graded) return 'No answers'
  return needed ? `${decision.graded} of ${needed}` : `${decision.graded}`
}

/** A proposed change's key: its decision's name, or revert:<name> for a revert. */
export function changeKey(item: { key?: string; name?: string; decision?: string }): string {
  return item.key ?? item.name ?? item.decision ?? ''
}

/** The decisions a run moves, in the order it found them, and those that stay. */
export function splitDecisions(result: RSIResult | undefined) {
  const decisions = result?.decisions ?? []
  return {
    moving: decisions.filter((decision) => decision.move),
    staying: decisions.filter((decision) => !decision.move),
  }
}

export type StayTone = 'success' | 'neutral' | 'info' | 'warning'

export function stayTone(state: RSIDecisionState | undefined): StayTone {
  switch (state) {
    case 'good_fit':
      return 'success'
    case 'lowest':
    case 'highest':
      return 'info'
    case 'held':
    case 'rejected':
    case 'checking':
    case 'shadow_short':
      return 'warning'
    default:
      return 'neutral'
  }
}

export function money(amount: number | null | undefined, currency = 'USD'): string {
  if (amount === null || amount === undefined) return '—'
  try {
    return new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency,
      minimumFractionDigits: 2,
      maximumFractionDigits: amount && amount < 1 ? 4 : 2,
    }).format(amount)
  } catch {
    return `${amount.toFixed(2)} ${currency}`
  }
}

export function relativeTime(iso: string | undefined, now = Date.now()): string {
  if (!iso) return ''
  const seconds = Math.max(0, Math.round((now - new Date(iso).getTime()) / 1000))
  if (seconds < 45) return 'just now'
  if (seconds < 3600) return `${Math.round(seconds / 60)} min ago`
  if (seconds < 86400) return `${Math.round(seconds / 3600)} h ago`
  return new Date(iso).toLocaleDateString()
}
