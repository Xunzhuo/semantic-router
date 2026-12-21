import { useState, type ReactNode } from 'react'
import { motion } from 'framer-motion'
import {
  ArrowDown,
  ArrowUp,
  Check,
  CircleAlert,
  CircleCheck,
  CircleDashed,
  Clock,
  Eye,
  EyeOff,
  Loader2,
  ShieldCheck,
  Sparkles,
  TriangleAlert,
  Undo2,
  X,
  type LucideIcon,
} from 'lucide-react'
import {
  Badge,
  Button,
  Dialog,
  DialogBody,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  Field,
  IconTile,
  Input,
  MiniBar,
  StatusDot,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
  cn,
} from '../ui'
import {
  BASIS_TITLES,
  RUN_PHASES,
  VERDICTS,
  coverageText,
  historyTitle,
  historyTone,
  money,
  phaseStates,
  relativeTime,
  rungModel,
  stayTone,
  verdictSegments,
  type HistoryTone,
  type RSIChange,
  type RSIChangeState,
  type RSIDecisionEvidence,
  type RSIHistoryEntry,
  type RSIResult,
  type RSIRun,
  type RSIShadow,
  type RSITally,
} from './selfEvolutionSupport'

type Ladder = NonNullable<RSIResult['ladder']>

/** A model's name short enough for a rung: the part after its vendor, except for the Router's own. */
function shortModel(label: string): string {
  const model = rungModel(label)
  const [vendor, ...rest] = model.split('/')
  const extra = label.slice(model.length)
  return rest.length && vendor !== 'vllm-sr' ? rest.join('/') + extra : label
}

export function SummaryCell({
  label,
  value,
  sub,
  children,
  testId,
}: {
  label: string
  value: ReactNode
  sub?: ReactNode
  children?: ReactNode
  testId?: string
}) {
  return (
    <div className="flex min-w-0 flex-col gap-1 bg-card px-4 py-3" data-testid={testId}>
      <span className="text-xs text-subtle-foreground">{label}</span>
      <span className="truncate text-[15px] font-semibold tabular">{value}</span>
      {children}
      {sub ? <span className="truncate text-xs text-muted-foreground">{sub}</span> : null}
    </div>
  )
}

export function SummaryStrip({ children }: { children: ReactNode }) {
  return (
    <section
      aria-label="Summary"
      className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-border bg-border lg:grid-cols-4"
      data-testid="rsi-summary"
    >
      {children}
    </section>
  )
}

export function RunProgress({ run }: { run: RSIRun }) {
  const states = phaseStates(run.phase)
  return (
    <ol className="flex flex-wrap items-center gap-x-4 gap-y-1.5" data-testid="rsi-running">
      {RUN_PHASES.map((phase, index) => (
        <li
          key={phase.id}
          className="flex items-center gap-1.5 text-xs"
          data-state={states[index]}
        >
          {states[index] === 'done' ? (
            <Check className="size-3.5 text-success" />
          ) : states[index] === 'current' ? (
            <Loader2 className="size-3.5 animate-spin text-primary" />
          ) : (
            <span className="mx-[5px] size-1 rounded-full bg-subtle-foreground" />
          )}
          <span className={cn(states[index] === 'upcoming' && 'text-muted-foreground')}>
            {phase.label}
            {phase.id === 'weighing' && run.records ? ` (${run.records} answers)` : ''}
          </span>
        </li>
      ))}
    </ol>
  )
}

export function VerdictBar({ tally, label }: { tally: RSITally; label?: string }) {
  const segments = verdictSegments(tally)
  return (
    <div className="flex flex-col gap-1.5">
      <div
        className="flex h-2 overflow-hidden rounded-full bg-secondary"
        role="img"
        aria-label={`${label ? `${label}: ` : ''}${segments
          .map((segment) => `${segment.count} ${segment.label.toLowerCase()}`)
          .join(', ')}`}
      >
        {segments.map((segment) => (
          <motion.span
            key={segment.key}
            className={cn('h-full', segment.className)}
            initial={{ width: 0 }}
            animate={{ width: `${segment.share * 100}%` }}
            transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
          />
        ))}
      </div>
      <span className="flex flex-wrap gap-x-3 gap-y-1 text-[11.5px] text-muted-foreground">
        {label ? <span className="font-medium text-foreground/80">{label}</span> : null}
        {VERDICTS.map((verdict) =>
          tally[verdict.key] ? (
            <span key={verdict.key} className="inline-flex items-center gap-1 tabular">
              <span className={cn('size-2 rounded-full', verdict.className)} />
              {tally[verdict.key]} {verdict.label.toLowerCase()}
            </span>
          ) : null,
        )}
      </span>
    </div>
  )
}

/** The recipe's ladder as stairs, with the rung a decision starts on now and the one proposed. */
export function RungLadder({
  ladder,
  from,
  to,
}: {
  ladder: Ladder
  from: number
  to: number | undefined
}) {
  return (
    <ol
      className="grid items-end gap-1.5"
      style={{ gridTemplateColumns: `repeat(${ladder.length}, minmax(0, 1fr))` }}
      aria-label={`Ladder: starts on rung ${from + 1} of ${ladder.length} now${
        to === undefined ? '' : `, rung ${to + 1} proposed`
      }`}
      data-testid="rsi-ladder"
    >
      {ladder.map((rung, index) => {
        const now = index === from
        const next = index === to
        return (
          <li key={rung.rung} className="flex min-w-0 flex-col gap-1" title={rung.label}>
            <span
              className={cn(
                'flex h-4 items-center justify-center gap-0.5 text-[10.5px] font-medium',
                next ? 'text-primary' : 'text-subtle-foreground',
              )}
            >
              {now ? 'Now' : null}
              {next ? (
                <>
                  {to !== undefined && to > from ? (
                    <ArrowUp className="size-3" />
                  ) : (
                    <ArrowDown className="size-3" />
                  )}
                  Proposed
                </>
              ) : null}
            </span>
            <span
              className={cn(
                'block w-full rounded-t-md border-t-2',
                next
                  ? 'border-primary bg-gradient-to-t from-primary/10 to-primary/30'
                  : now
                    ? 'border-subtle-foreground/70 bg-muted'
                    : 'border-border bg-surface-subtle',
              )}
              style={{ height: 10 + index * 9 }}
            />
            <span
              className={cn(
                'truncate text-center text-[11px]',
                now || next ? 'font-medium text-foreground' : 'text-muted-foreground',
              )}
            >
              {shortModel(rung.label)}
            </span>
          </li>
        )
      })}
    </ol>
  )
}

function decidedBadge(state: RSIChangeState, at: string | undefined) {
  switch (state) {
    case 'accepted':
      return (
        <Badge tone="success" data-testid="rsi-decided">
          <Check /> Accepted {relativeTime(at)}
        </Badge>
      )
    case 'rejected':
      return (
        <Badge tone="outline" data-testid="rsi-decided">
          <X /> Rejected {relativeTime(at)}
        </Badge>
      )
    default:
      return (
        <Badge tone="outline" data-testid="rsi-decided">
          Replaced by a newer run
        </Badge>
      )
  }
}

export function ChangeRow({
  decision,
  change,
  ladder,
  state,
  invalid,
  at,
  writable,
  busy,
  index,
  onAccept,
  onReject,
}: {
  decision: RSIDecisionEvidence
  change?: RSIChange
  ladder: Ladder
  state: RSIChangeState
  invalid?: string
  at?: string
  writable: boolean
  busy: boolean
  index: number
  onAccept: () => void
  onReject: () => void
}) {
  const up = decision.move === 'up'
  const revert = change?.kind === 'revert' || decision.state === 'revert'
  const basis = decision.basis ?? change?.basis ?? 'graded'
  return (
    <motion.li
      initial={{ opacity: 0, y: 4 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: index * 0.04, duration: 0.25 }}
      className="flex flex-col gap-4 px-4 py-4"
      data-testid={`rsi-change-${decision.key ?? decision.name}`}
    >
      <div className="flex flex-wrap items-start gap-3">
        <IconTile
          icon={revert ? Undo2 : up ? ArrowUp : ArrowDown}
          tone={revert ? 'gold' : up ? 'orange' : 'teal'}
          size="sm"
        />
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-[13px] font-semibold">{decision.name}</span>
            <Badge tone={revert ? 'gold' : up ? 'warning' : 'teal'} size="sm">
              {revert ? 'Revert' : up ? 'One rung up' : 'One rung down'}
            </Badge>
            <Badge tone="outline" size="sm">
              {BASIS_TITLES[basis]}
            </Badge>
          </span>
          {decision.description ? (
            <span className="text-xs text-muted-foreground">{decision.description}</span>
          ) : null}
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {state === 'proposed' ? (
            <>
              <Button
                variant="ghost"
                size="sm"
                onClick={onReject}
                disabled={!writable || busy}
                data-testid={`rsi-reject-${decision.key ?? decision.name}`}
              >
                <X /> Reject
              </Button>
              <Button
                size="sm"
                onClick={onAccept}
                disabled={!writable || busy || Boolean(invalid)}
                data-testid={`rsi-accept-${decision.key ?? decision.name}`}
              >
                {busy ? <Loader2 className="animate-spin" /> : <Check />} Accept
              </Button>
            </>
          ) : (
            decidedBadge(state, at)
          )}
        </div>
      </div>
      <div className="grid gap-x-6 gap-y-4 md:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <RungLadder ladder={ladder} from={decision.rung} to={decision.to_rung} />
        <div className="flex min-w-0 flex-col gap-2">
          <VerdictBar tally={decision} label="Graded" />
          {decision.shadow?.graded ? (
            <VerdictBar tally={decision.shadow} label="Shadow, rung below" />
          ) : null}
          <p className="text-[12.5px] leading-relaxed text-muted-foreground">
            {decision.detail ?? decision.reason}
          </p>
        </div>
      </div>
      {invalid ? (
        <p className="flex items-start gap-2 text-xs text-destructive">
          <CircleAlert className="mt-px size-3.5 shrink-0" /> The Router would refuse this change:{' '}
          {invalid}
        </p>
      ) : null}
      {change?.no_reading_start || change?.shadow?.from.length ? (
        <ul className="flex flex-col gap-1 text-xs text-muted-foreground">
          {change.no_reading_start ? (
            <li>
              Instructions System One can’t read start on {decision.name}’s first model too, so
              that start moves with it.
            </li>
          ) : null}
          {change.shadow?.from.length ? (
            <li>
              {change.shadow.to.length
                ? `Its shadow answers move to ${shortModel(change.shadow.to[0])}, the rung below its new start.`
                : 'It stops taking shadow answers: there’s no rung below its new start.'}
            </li>
          ) : null}
        </ul>
      ) : null}
    </motion.li>
  )
}

export function StaysTable({
  decisions,
  ladder,
}: {
  decisions: RSIDecisionEvidence[]
  ladder: Ladder
}) {
  return (
    <div className="overflow-hidden rounded-xl border border-border" data-testid="rsi-stays">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Decision</TableHead>
            <TableHead>Starts on</TableHead>
            <TableHead className="w-[132px]">Graded</TableHead>
            <TableHead>Why it stays</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {decisions.map((decision) => {
            const needed = decision.needed ?? 0
            const enough = needed > 0 && decision.graded >= needed
            return (
              <TableRow key={decision.name} data-testid={`rsi-stay-${decision.name}`}>
                <TableCell className="align-top">
                  <span className="flex flex-col">
                    <span className="font-mono text-[12.5px] font-medium">{decision.name}</span>
                    {decision.description ? (
                      <span className="max-w-[220px] truncate text-[11.5px] text-subtle-foreground">
                        {decision.description}
                      </span>
                    ) : null}
                  </span>
                </TableCell>
                <TableCell className="align-top">
                  <span className="flex flex-col">
                    <span className="text-[12.5px]">
                      {shortModel(ladder[decision.rung]?.label ?? decision.starts_on)}
                    </span>
                    <span className="text-[11.5px] text-subtle-foreground">
                      Rung {decision.rung + 1} of {ladder.length}
                    </span>
                  </span>
                </TableCell>
                <TableCell className="align-top">
                  <span className="flex flex-col gap-1.5 pt-0.5">
                    <span className="text-[12.5px] tabular">{coverageText(decision)}</span>
                    {needed ? (
                      <MiniBar
                        value={Math.min(decision.graded, needed)}
                        max={needed}
                        tone={enough ? 'green' : 'slate'}
                        className="w-20"
                      />
                    ) : null}
                  </span>
                </TableCell>
                <TableCell className="align-top whitespace-normal">
                  <span className="flex items-start gap-2 text-[12.5px]">
                    <StatusDot tone={stayTone(decision.state)} className="mt-1.5" />
                    <span title={decision.detail}>{decision.reason}</span>
                  </span>
                </TableCell>
              </TableRow>
            )
          })}
        </TableBody>
      </Table>
    </div>
  )
}

export interface ShadowDraft {
  enabled: boolean
  rate: string
  cap: string
}

export function shadowDraftError(draft: ShadowDraft): string | undefined {
  const rate = Number(draft.rate)
  const cap = Number(draft.cap)
  if (!Number.isFinite(rate) || rate <= 0 || rate > 100) return 'Choose a rate from 1 to 100%.'
  if (!Number.isFinite(cap) || cap <= 0) return 'Set a daily cap above zero.'
  return undefined
}

export function ShadowPanel({
  shadow,
  writable,
  saving,
  onApply,
}: {
  shadow: RSIShadow
  writable: boolean
  saving: boolean
  onApply: (draft: ShadowDraft) => void
}) {
  const initial = {
    enabled: shadow.enabled,
    rate: String(Math.round(shadow.sample_rate * 100)),
    cap: shadow.daily_cap ? String(shadow.daily_cap) : '2',
  }
  const [draft, setDraft] = useState<ShadowDraft>(initial)
  const [confirm, setConfirm] = useState<ShadowDraft | null>(null)
  const error = shadowDraftError(draft)
  const changed =
    shadow.enabled &&
    (draft.rate !== initial.rate || Number(draft.cap) !== Number(initial.cap))
  const cap = shadow.daily_cap ?? 0
  const spent = shadow.spent_today ?? 0
  const disabled = !writable || saving || !shadow.available
  return (
    <section
      className="flex flex-col rounded-xl border border-border bg-card"
      aria-labelledby="rsi-shadow-title"
      data-testid="rsi-shadow"
    >
      <div className="flex items-start gap-4 p-4">
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <h2 id="rsi-shadow-title" className="flex items-center gap-2 text-[15px] font-semibold">
            Shadow answers
            <Badge tone={shadow.enabled ? 'success' : 'outline'} size="sm">
              {shadow.enabled ? 'On' : 'Off'}
            </Badge>
          </h2>
          <p className="max-w-2xl text-[13px] text-muted-foreground">
            A sampled copy of each decision’s requests also runs on the rung below its start, so a
            move down is measured, not only graded. Users never see a shadow answer, and it costs
            model calls, capped per day.
          </p>
          {!shadow.available && shadow.message ? (
            <p className="text-xs text-muted-foreground">{shadow.message}</p>
          ) : null}
        </div>
        <Switch
          checked={shadow.enabled}
          onCheckedChange={(enabled) => setConfirm({ ...draft, enabled })}
          disabled={disabled || (!shadow.enabled && Boolean(error))}
          aria-label="Shadow answers"
          data-testid="rsi-shadow-switch"
        />
      </div>
      <div className="grid gap-4 border-t border-border px-4 py-3.5 sm:grid-cols-[120px_140px_minmax(0,1fr)]">
        <Field label="Sample rate" htmlFor="rsi-shadow-rate">
          <span className="flex items-center gap-1.5">
            <Input
              id="rsi-shadow-rate"
              type="number"
              min={1}
              max={100}
              value={draft.rate}
              onChange={(event) => setDraft({ ...draft, rate: event.target.value })}
              className="w-20 tabular"
              disabled={!writable}
            />
            <span className="text-xs text-muted-foreground">%</span>
          </span>
        </Field>
        <Field label="Daily cap" htmlFor="rsi-shadow-cap">
          <span className="flex items-center gap-1.5">
            <Input
              id="rsi-shadow-cap"
              type="number"
              min={0.01}
              step={0.5}
              value={draft.cap}
              onChange={(event) => setDraft({ ...draft, cap: event.target.value })}
              className="w-24 tabular"
              disabled={!writable}
            />
            <span className="text-xs text-muted-foreground">{shadow.currency}</span>
          </span>
        </Field>
        <div className="flex min-w-0 flex-col justify-end gap-1.5" data-testid="rsi-shadow-spend">
          {shadow.enabled ? (
            <>
              <span className="flex items-baseline justify-between gap-2 text-[12.5px]">
                <span>
                  Today <span className="font-medium tabular">{money(spent, shadow.currency)}</span>{' '}
                  of {money(cap, shadow.currency)}
                </span>
                <span className="text-xs text-muted-foreground tabular">
                  {shadow.answers_today ?? 0} answers
                  {shadow.refused_today ? `, ${shadow.refused_today} refused at the cap` : ''}
                </span>
              </span>
              <MiniBar
                value={Math.min(spent, cap)}
                max={cap || 1}
                tone={cap && spent >= cap ? 'orange' : 'blue'}
              />
            </>
          ) : (
            <span className="text-xs text-muted-foreground">
              {shadow.plan.length
                ? `It would run for ${shadow.plan.length} ${shadow.plan.length === 1 ? 'decision' : 'decisions'}, such as ${shadow.plan[0].decision} on ${shortModel(shadow.plan[0].model)}.`
                : 'No decision starts above the lowest rung, so there’s nothing to shadow.'}
            </span>
          )}
        </div>
      </div>
      {error || changed ? (
        <div className="flex items-center gap-3 border-t border-border px-4 py-2.5">
          {error ? <span className="text-xs text-destructive">{error}</span> : null}
          {changed && !error ? (
            <Button
              size="sm"
              className="ml-auto"
              onClick={() => setConfirm({ ...draft, enabled: true })}
              disabled={disabled}
            >
              Save changes
            </Button>
          ) : null}
        </div>
      ) : null}
      <Dialog open={confirm !== null} onOpenChange={(open) => (open ? null : setConfirm(null))}>
        <DialogContent size="md" data-testid="rsi-shadow-confirm">
          <DialogHeader>
            <DialogTitle>
              {confirm?.enabled
                ? shadow.enabled
                  ? 'Change shadow answers?'
                  : 'Turn on shadow answers?'
                : 'Turn off shadow answers?'}
            </DialogTitle>
            <DialogDescription>
              It’s a change to the Router’s configuration: the Router checks it, then applies it,
              as any save does.
            </DialogDescription>
          </DialogHeader>
          <DialogBody className="flex flex-col gap-3 text-[13px]">
            {confirm?.enabled ? (
              <>
                <p>
                  {shadow.plan.length} {shadow.plan.length === 1 ? 'decision gets' : 'decisions get'}{' '}
                  a shadow on the rung below its start, sampled at {confirm.rate}% and capped at{' '}
                  {money(Number(confirm.cap), shadow.currency)} a day across all of them:
                </p>
                <ul className="max-h-48 overflow-y-auto rounded-lg border border-border text-[12.5px]">
                  {shadow.plan.map((item) => (
                    <li
                      key={item.decision}
                      className="flex justify-between gap-3 border-b border-border px-3 py-1.5 last:border-0"
                    >
                      <span className="font-mono">{item.decision}</span>
                      <span className="truncate text-muted-foreground">
                        {shortModel(item.model)}
                      </span>
                    </li>
                  ))}
                </ul>
                <p className="text-xs text-muted-foreground">
                  Router Replay keeps each shadow answer’s first 4 KB so graders can grade it; no
                  request text is added. A decision that moves takes its shadow along.
                </p>
              </>
            ) : (
              <p>Every decision’s shadow goes; graded shadow answers stay in Router Replay.</p>
            )}
          </DialogBody>
          <DialogFooter>
            <Button variant="ghost" onClick={() => setConfirm(null)}>
              Cancel
            </Button>
            <Button
              onClick={() => {
                if (confirm) onApply(confirm)
                setConfirm(null)
              }}
              disabled={saving}
              data-testid="rsi-shadow-apply"
            >
              {saving ? <Loader2 className="animate-spin" /> : <Check />}
              {confirm?.enabled
                ? shadow.enabled
                  ? 'Accept the change'
                  : 'Accept and turn on'
                : 'Accept and turn off'}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </section>
  )
}

const HISTORY_ICONS: Record<string, LucideIcon> = {
  proposed: Sparkles,
  accepted: Check,
  rejected: X,
  reverted: Undo2,
  no_change: CircleCheck,
  not_enough_evidence: CircleDashed,
  not_tunable: CircleDashed,
  failed: CircleAlert,
  shadow_on: Eye,
  shadow_off: EyeOff,
  shadow_changed: Eye,
}

const TONE_RING: Record<HistoryTone, string> = {
  brand: 'bg-primary-soft text-primary',
  success: 'bg-success-soft text-success',
  warning: 'bg-warning-soft text-warning',
  danger: 'bg-destructive-soft text-destructive',
  info: 'bg-info-soft text-info',
  neutral: 'bg-secondary text-muted-foreground',
}

function historyIcon(entry: RSIHistoryEntry): LucideIcon {
  if (entry.event === 'check') {
    return entry.state === 'waiting' ? Clock : entry.state === 'worse' ? TriangleAlert : ShieldCheck
  }
  return HISTORY_ICONS[entry.event] ?? Sparkles
}

export function HistoryTimeline({ history }: { history: RSIHistoryEntry[] }) {
  const [all, setAll] = useState(false)
  const shown = all ? history : history.slice(0, 8)
  return (
    <div className="flex flex-col gap-2">
      <ol className="flex flex-col" data-testid="rsi-history">
        {shown.map((entry, index) => {
          const Icon = historyIcon(entry)
          const tone = historyTone(entry)
          return (
            <li
              key={`${entry.at}-${entry.event}-${entry.decision ?? ''}-${index}`}
              className="flex gap-3"
              data-event={entry.event}
            >
              <span className="flex flex-col items-center">
                <span
                  className={cn(
                    'grid size-6 shrink-0 place-items-center rounded-full',
                    TONE_RING[tone],
                  )}
                >
                  <Icon className="size-3.5" />
                </span>
                {index < shown.length - 1 ? <span className="w-px flex-1 bg-border" /> : null}
              </span>
              <div className="flex min-w-0 flex-1 flex-col gap-0.5 pb-4">
                <span className="flex items-baseline justify-between gap-3">
                  <span className="text-[13px] font-medium">{historyTitle(entry)}</span>
                  <time
                    dateTime={entry.at}
                    className="shrink-0 text-xs text-subtle-foreground"
                    title={new Date(entry.at).toLocaleString()}
                  >
                    {relativeTime(entry.at)}
                  </time>
                </span>
                {entry.summary ? (
                  <span className="text-xs text-muted-foreground">{entry.summary}</span>
                ) : null}
              </div>
            </li>
          )
        })}
      </ol>
      {history.length > 8 ? (
        <Button variant="ghost" size="sm" className="self-start" onClick={() => setAll(!all)}>
          {all ? 'Show fewer' : `Show all ${history.length}`}
        </Button>
      ) : null}
    </div>
  )
}
