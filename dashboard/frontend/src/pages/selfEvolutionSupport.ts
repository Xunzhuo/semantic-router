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

export interface RSIDecisionEvidence {
  name: string
  description?: string
  rung: number
  starts_on: string
  answers: number
  graded: number
  good_fit: number
  overprovisioned: number
  underpowered: number
  failed: number
  move: 'up' | 'down' | null
  to_rung?: number
  ends_on?: string
  rate?: number
  lower_bound?: number
  threshold?: number
  reason: string
}

export interface RSIChange {
  decision: string
  move: 'up' | 'down'
  from_rung: number
  to_rung: number
  from: RSIModelRef[]
  to: RSIModelRef[]
  /** The recipe's start for instructions System One can't read, when it moves with the decision. */
  no_reading_start?: {
    from: { decision: string; model?: string }
    to: { decision: string; model?: string }
  }
}

export interface RSIResult {
  status: 'proposed' | 'no_change' | 'not_enough_evidence' | 'not_tunable'
  summary: string
  goal?: { id: string; title: string; up_at: number; down_at: number; min_answers: number }
  recipe?: { name: string; decisions: number }
  evidence?: { records: number; graded: number; since?: string | null; until?: string | null }
  ladder?: { rung: number; label: string; models: RSIModelRef[] }[]
  decisions?: RSIDecisionEvidence[]
  changes?: RSIChange[]
}

export interface RSIProposal {
  id: string
  created_at: string
  goal: string
  result: RSIResult
  invalid?: string
  decided?: 'accepted' | 'rejected'
  decided_at?: string
}

export interface RSIHistoryEntry {
  at: string
  event: string
  goal?: string
  summary?: string
  changes?: number
  proposal_id?: string
}

export interface RSIStatus {
  engine: RSIEngine
  recipe?: { name: string; title: string; decisions: number }
  run: RSIRun
  proposal?: RSIProposal
  history: RSIHistoryEntry[]
  goals: RSIGoal[]
  readonly: boolean
}

export const RUN_PHASES: readonly { id: string; label: string }[] = [
  { id: 'reading_replay', label: 'Reading Router Replay' },
  { id: 'weighing', label: 'Weighing the graded answers' },
  { id: 'validating', label: 'Checking the change with the Router' },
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

/** A decision's graded answers as shares of a bar, largest first within the verdict order. */
export function verdictSegments(decision: RSIDecisionEvidence) {
  return VERDICTS.map((verdict) => ({
    ...verdict,
    count: decision[verdict.key],
    share: decision.graded ? decision[verdict.key] / decision.graded : 0,
  })).filter((segment) => segment.count > 0)
}

export function percent(value: number | undefined): string {
  return value === undefined ? '—' : `${Math.round(value * 100)}%`
}

/** The page's words for what a run found. */
export const RESULT_TITLES: Record<RSIResult['status'], string> = {
  proposed: 'Changes proposed',
  no_change: 'No change needed',
  not_enough_evidence: 'Not enough graded answers yet',
  not_tunable: 'This recipe can’t be tuned here',
}

export function historyTitle(entry: RSIHistoryEntry): string {
  switch (entry.event) {
    case 'proposed':
      return `${entry.changes ?? 0} ${entry.changes === 1 ? 'change' : 'changes'} proposed`
    case 'accepted':
      return `Accepted ${entry.changes ?? 0} ${entry.changes === 1 ? 'change' : 'changes'}`
    case 'rejected':
      return 'Rejected the proposal'
    case 'no_change':
      return 'No change needed'
    case 'not_enough_evidence':
      return 'Not enough graded answers'
    case 'not_tunable':
      return 'Recipe can’t be tuned'
    case 'failed':
      return 'Run failed'
    default:
      return entry.event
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

export function relativeTime(iso: string | undefined, now = Date.now()): string {
  if (!iso) return ''
  const seconds = Math.max(0, Math.round((now - new Date(iso).getTime()) / 1000))
  if (seconds < 45) return 'just now'
  if (seconds < 3600) return `${Math.round(seconds / 60)} min ago`
  if (seconds < 86400) return `${Math.round(seconds / 3600)} h ago`
  return new Date(iso).toLocaleDateString()
}
