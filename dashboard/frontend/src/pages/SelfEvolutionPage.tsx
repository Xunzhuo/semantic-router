import { useCallback, useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import {
  ArrowDown,
  ArrowRight,
  ArrowUp,
  Check,
  ChevronDown,
  CircleAlert,
  CircleCheck,
  History,
  Loader2,
  Play,
  Sparkles,
  X,
} from 'lucide-react'
import {
  Alert,
  Badge,
  Button,
  Card,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
  EmptyState,
  Field,
  IconTile,
  Input,
  PageContainer,
  PageHeader,
  RadioGroup,
  RadioGroupItem,
  Skeleton,
  StatusDot,
  cn,
  toast,
} from '../ui'
import { useAuthUser } from '../contexts/AuthContext'
import { useReadonly } from '../contexts/ReadonlyContext'
import { canDeployConfig } from '../utils/accessControl'
import { readDecisionModelApplyResult } from './decisionModelManagement'
import {
  RESULT_TITLES,
  RUN_PHASES,
  VERDICTS,
  goalTitle,
  historyTitle,
  phaseStates,
  relativeTime,
  rungTitle,
  verdictSegments,
  type RSIChange,
  type RSIDecisionEvidence,
  type RSIProposal,
  type RSIStatus,
} from './selfEvolutionSupport'

const STATUS_PATH = '/api/rsi/status'

async function readError(response: Response): Promise<string> {
  try {
    const data = (await response.json()) as { message?: string; error?: string }
    return data.message || data.error || `HTTP ${response.status}`
  } catch {
    return `HTTP ${response.status}`
  }
}

async function post(path: string, body: unknown): Promise<Response> {
  return fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(body),
  })
}

function VerdictBar({ decision }: { decision: RSIDecisionEvidence }) {
  const segments = verdictSegments(decision)
  return (
    <div className="flex flex-col gap-1.5">
      <div
        className="flex h-2 overflow-hidden rounded-full bg-secondary"
        role="img"
        aria-label={segments
          .map((segment) => `${segment.count} ${segment.label.toLowerCase()}`)
          .join(', ')}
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
        {VERDICTS.map((verdict) => (
          <span key={verdict.key} className="inline-flex items-center gap-1 tabular">
            <span className={cn('size-2 rounded-full', verdict.className)} />
            {decision[verdict.key]} {verdict.label.toLowerCase()}
          </span>
        ))}
      </span>
    </div>
  )
}

function ChangeCard({
  decision,
  change,
  rungs,
  index,
}: {
  decision: RSIDecisionEvidence
  change?: RSIChange
  rungs?: number
  index: number
}) {
  const up = decision.move === 'up'
  return (
    <motion.article
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: index * 0.05, duration: 0.3 }}
      className="flex flex-col gap-3 rounded-xl border border-border bg-card p-4"
      data-testid={`rsi-change-${decision.name}`}
    >
      <div className="flex items-start gap-3">
        <IconTile icon={up ? ArrowUp : ArrowDown} tone={up ? 'orange' : 'teal'} size="sm" />
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-[13px] font-semibold">{decision.name}</span>
            <Badge tone={up ? 'warning' : 'teal'} size="sm">
              {up ? 'Starts one rung higher' : 'Starts one rung lower'}
            </Badge>
          </span>
          {decision.description ? (
            <span className="text-xs text-muted-foreground">{decision.description}</span>
          ) : null}
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-2 text-[12.5px]">
        <span className="flex flex-col gap-0.5 rounded-md border border-border bg-surface-subtle px-2 py-1">
          <span className="text-[11px] text-subtle-foreground">
            {rungTitle(decision.rung, rungs)}
          </span>
          <span className="font-mono text-muted-foreground line-through decoration-muted-foreground/50">
            {decision.starts_on}
          </span>
        </span>
        <ArrowRight className="size-3.5 text-subtle-foreground" />
        <span className="flex flex-col gap-0.5 rounded-md border border-primary/40 bg-primary-soft px-2 py-1">
          <span className="text-[11px] text-subtle-foreground">
            {rungTitle(decision.to_rung, rungs)}
          </span>
          <span className="font-mono font-medium">{decision.ends_on}</span>
        </span>
      </div>
      <VerdictBar decision={decision} />
      <p className="text-xs leading-relaxed text-muted-foreground">{decision.reason}</p>
      {change?.no_reading_start ? (
        <p className="rounded-lg bg-surface-subtle px-3 py-2 text-xs leading-relaxed text-muted-foreground">
          Instructions System One gives no reading (its call failed, timed out or wasn’t sure) start
          on {decision.name}’s first model too, so that start moves with it.
        </p>
      ) : null}
    </motion.article>
  )
}

function ProposalCard({
  proposal,
  goals,
  writable,
  busy,
  onAccept,
  onReject,
}: {
  proposal: RSIProposal
  goals: RSIStatus['goals']
  writable: boolean
  busy: 'accept' | 'reject' | null
  onAccept: () => void
  onReject: () => void
}) {
  const result = proposal.result
  const moving = (result.decisions ?? []).filter((decision) => decision.move)
  const staying = (result.decisions ?? []).filter((decision) => !decision.move)
  const proposed = result.status === 'proposed'
  const tone = proposed ? 'brand' : result.status === 'no_change' ? 'success' : 'neutral'
  return (
    <Card className="gap-0 overflow-hidden p-0" data-testid="rsi-result">
      <div
        className={cn(
          'flex flex-wrap items-start gap-3 border-b border-border px-5 py-4',
          tone === 'brand'
            ? 'bg-primary-soft/40'
            : tone === 'success'
              ? 'bg-success-soft/40'
              : 'bg-surface-subtle',
        )}
      >
        {proposed ? (
          <IconTile icon={Sparkles} tone="violet" size="md" />
        ) : result.status === 'no_change' ? (
          <IconTile icon={CircleCheck} tone="green" size="md" />
        ) : (
          <IconTile icon={CircleAlert} tone="slate" size="md" />
        )}
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="text-[15px] font-semibold">{RESULT_TITLES[result.status]}</span>
          <span className="text-[13px] text-muted-foreground">{result.summary}</span>
          <span className="mt-1 flex flex-wrap gap-x-3 text-xs text-subtle-foreground">
            <span>{goalTitle(goals, proposal.goal)}</span>
            {result.evidence ? (
              <span className="tabular">
                {result.evidence.graded} graded of {result.evidence.records} answers
              </span>
            ) : null}
            <span>{relativeTime(proposal.created_at)}</span>
          </span>
        </div>
        {proposal.decided ? (
          <Badge
            tone={proposal.decided === 'accepted' ? 'success' : 'outline'}
            data-testid="rsi-decided"
          >
            {proposal.decided === 'accepted' ? <Check /> : <X />}
            {proposal.decided === 'accepted' ? 'Accepted' : 'Rejected'}{' '}
            {relativeTime(proposal.decided_at)}
          </Badge>
        ) : null}
      </div>
      <div className="flex flex-col gap-4 px-5 py-4">
        {proposal.invalid ? (
          <Alert tone="warning" title="This change can’t be applied">
            {proposal.invalid}
          </Alert>
        ) : null}
        {moving.length ? (
          <div className="flex flex-col gap-3">
            {moving.map((decision, index) => (
              <ChangeCard
                key={decision.name}
                decision={decision}
                change={result.changes?.find((change) => change.decision === decision.name)}
                rungs={result.ladder?.length}
                index={index}
              />
            ))}
          </div>
        ) : null}
        {staying.length ? (
          <Collapsible defaultOpen={!moving.length}>
            <CollapsibleTrigger className="group flex w-full items-center gap-2 text-left text-[13px] font-medium">
              <ChevronDown className="size-4 text-muted-foreground transition-transform group-data-[state=closed]:-rotate-90" />
              {moving.length
                ? 'Decisions that stay where they start'
                : 'What the graded answers say'}
              <span className="text-xs font-normal text-subtle-foreground">{staying.length}</span>
            </CollapsibleTrigger>
            <CollapsibleContent>
              <ul className="mt-2 overflow-hidden rounded-xl border border-border">
                {staying.map((decision) => (
                  <li
                    key={decision.name}
                    className="grid grid-cols-1 gap-2 border-b border-border px-3.5 py-2.5 last:border-0 sm:grid-cols-[180px_minmax(0,1fr)]"
                  >
                    <span className="flex flex-col">
                      <span className="font-mono text-[12.5px] font-medium">{decision.name}</span>
                      <span className="truncate text-[11.5px] text-subtle-foreground">
                        {rungTitle(decision.rung, result.ladder?.length)} · {decision.starts_on}
                      </span>
                    </span>
                    <span className="flex flex-col gap-1.5">
                      {decision.graded ? <VerdictBar decision={decision} /> : null}
                      <span className="text-xs text-muted-foreground">{decision.reason}</span>
                    </span>
                  </li>
                ))}
              </ul>
            </CollapsibleContent>
          </Collapsible>
        ) : null}
      </div>
      {proposed && !proposal.decided ? (
        <div className="flex flex-wrap items-center gap-3 border-t border-border bg-surface-subtle/60 px-5 py-3">
          <span className="text-xs text-muted-foreground">
            Accepting checks the change with the Router and applies it, as any save does.
          </span>
          <div className="ml-auto flex items-center gap-2">
            <Button
              variant="ghost"
              onClick={onReject}
              disabled={!writable || busy !== null}
              data-testid="rsi-reject"
            >
              {busy === 'reject' ? <Loader2 className="animate-spin" /> : <X />}
              Reject
            </Button>
            <Button
              onClick={onAccept}
              disabled={!writable || busy !== null || Boolean(proposal.invalid)}
              data-testid="rsi-accept"
            >
              {busy === 'accept' ? <Loader2 className="animate-spin" /> : <Check />}
              {moving.length === 1 ? 'Accept the change' : 'Accept the changes'}
            </Button>
          </div>
        </div>
      ) : null}
    </Card>
  )
}

function RunningCard({ status }: { status: RSIStatus }) {
  const states = phaseStates(status.run.phase)
  return (
    <Card className="gap-4 p-5" data-testid="rsi-running">
      <div className="flex items-center gap-3">
        <span className="grid size-9 place-items-center rounded-lg bg-primary-soft">
          <Loader2 className="size-4 animate-spin text-primary" />
        </span>
        <div className="flex flex-col">
          <span className="text-[15px] font-semibold">Running</span>
          <span className="text-xs text-muted-foreground">
            {goalTitle(status.goals, status.run.goal)} · started{' '}
            {relativeTime(status.run.started_at)}
          </span>
        </div>
      </div>
      <ol className="flex flex-col gap-2">
        {RUN_PHASES.map((phase, index) => (
          <li
            key={phase.id}
            className="flex items-center gap-2.5 text-[13px]"
            data-state={states[index]}
          >
            <span
              className={cn(
                'grid size-5 place-items-center rounded-full',
                states[index] === 'done'
                  ? 'bg-success text-white'
                  : states[index] === 'current'
                    ? 'bg-primary-soft text-primary'
                    : 'bg-secondary text-subtle-foreground',
              )}
            >
              {states[index] === 'done' ? (
                <Check className="size-3" />
              ) : states[index] === 'current' ? (
                <Loader2 className="size-3 animate-spin" />
              ) : (
                <span className="size-1.5 rounded-full bg-current" />
              )}
            </span>
            <span className={cn(states[index] === 'upcoming' && 'text-muted-foreground')}>
              {phase.label}
            </span>
            {phase.id === 'weighing' && status.run.records ? (
              <span className="text-xs tabular text-subtle-foreground">
                {status.run.records} answers
              </span>
            ) : null}
          </li>
        ))}
      </ol>
    </Card>
  )
}

export default function SelfEvolutionPage() {
  const user = useAuthUser()
  const { isReadonly } = useReadonly()
  const [status, setStatus] = useState<RSIStatus | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [goal, setGoal] = useState('balanced')
  const [minAnswers, setMinAnswers] = useState('8')
  const [starting, setStarting] = useState(false)
  const [busy, setBusy] = useState<'accept' | 'reject' | null>(null)

  const refresh = useCallback(async () => {
    try {
      const response = await fetch(STATUS_PATH, { headers: { Accept: 'application/json' } })
      if (!response.ok) throw new Error(await readError(response))
      setStatus((await response.json()) as RSIStatus)
      setLoadError(null)
    } catch (cause) {
      setLoadError(
        cause instanceof Error ? cause.message : 'Self-Evolution’s state is unavailable.',
      )
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])
  const running = status?.run.state === 'running'
  useEffect(() => {
    if (!running) return
    const timer = window.setInterval(() => void refresh(), 1000)
    return () => window.clearInterval(timer)
  }, [running, refresh])

  const writable = !isReadonly && !status?.readonly && canDeployConfig(user)
  const answers = Number(minAnswers)
  const answersError =
    !Number.isInteger(answers) || answers < 1 || answers > 1000
      ? 'Choose between 1 and 1000.'
      : undefined

  const run = async () => {
    if (answersError) return
    setStarting(true)
    try {
      const response = await post('/api/rsi/run', { goal, min_answers: answers })
      if (!response.ok) throw new Error(await readError(response))
      await refresh()
    } catch (cause) {
      toast.error('The run didn’t start', {
        description: cause instanceof Error ? cause.message : undefined,
      })
    } finally {
      setStarting(false)
    }
  }

  const decide = async (decision: 'accept' | 'reject') => {
    if (!status?.proposal) return
    setBusy(decision)
    try {
      const response = await post(`/api/rsi/${decision}`, { id: status.proposal.id })
      if (decision === 'accept') {
        const applied = await readDecisionModelApplyResult(response)
        toast.success('Accepted and applied', {
          description:
            applied.status === 'success'
              ? 'The Router took the change; new requests start on the new rungs.'
              : applied.message,
        })
      } else {
        if (!response.ok) throw new Error(await readError(response))
        toast.success('Proposal rejected', { description: 'The recipe stays as it is.' })
      }
    } catch (cause) {
      toast.error(
        decision === 'accept' ? 'The change wasn’t applied' : 'The proposal wasn’t rejected',
        {
          description: cause instanceof Error ? cause.message : undefined,
        },
      )
    } finally {
      setBusy(null)
      void refresh()
    }
  }

  if (!status && !loadError) {
    return (
      <PageContainer>
        <div className="flex flex-col gap-4">
          <Skeleton className="h-12 w-80" />
          <Skeleton className="h-72 w-full" />
        </div>
      </PageContainer>
    )
  }

  const goals = status?.goals ?? []
  const proposal = status?.proposal
  return (
    <PageContainer>
      <PageHeader
        icon={<IconTile icon={Sparkles} tone="violet" size="lg" />}
        title="Self-Evolution"
        description="Tunes where each decision of your recipe starts on its model ladder, from the answers people and graders marked in Router Replay. Run it once real traffic is graded; nothing changes until you accept."
      />
      {loadError ? (
        <Alert tone="danger" title="Self-Evolution’s state is unavailable" className="mb-4">
          {loadError}
        </Alert>
      ) : null}
      {status && !status.engine.ready ? (
        <div className="mb-4" data-testid="rsi-engine">
          <Alert tone="danger" title="The Self-Evolution engine isn’t available">
            {status.engine.message}
          </Alert>
        </div>
      ) : null}
      {status ? (
        <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-[360px_minmax(0,1fr)]">
          <Card className="gap-5 p-5" data-testid="rsi-form">
            <div className="flex flex-col gap-1.5">
              <span className="text-xs font-medium text-subtle-foreground">Recipe</span>
              {status.recipe ? (
                <span className="flex items-center gap-2.5">
                  <StatusDot tone="success" />
                  <span className="text-[14px] font-semibold">{status.recipe.title}</span>
                  <span className="text-xs text-muted-foreground">
                    {status.recipe.decisions} decisions
                  </span>
                </span>
              ) : (
                <span className="text-[13px] text-muted-foreground">No active recipe</span>
              )}
            </div>
            <div className="flex flex-col gap-2">
              <span className="text-xs font-medium text-subtle-foreground">Goal</span>
              <RadioGroup value={goal} onValueChange={setGoal} aria-label="Goal" className="gap-2">
                {goals.map((option) => (
                  <label
                    key={option.id}
                    className={cn(
                      'flex gap-3 rounded-lg border bg-card px-3 py-2.5 transition-[border-color,box-shadow]',
                      goal === option.id
                        ? 'border-primary shadow-[0_0_0_3px_var(--ring)]'
                        : 'border-border hover:border-border-strong',
                    )}
                  >
                    <RadioGroupItem value={option.id} className="mt-0.5" />
                    <span className="flex flex-col gap-0.5">
                      <span className="text-[13px] font-medium">{option.title}</span>
                      <span className="text-xs text-muted-foreground">{option.summary}</span>
                    </span>
                  </label>
                ))}
              </RadioGroup>
            </div>
            <Collapsible>
              <CollapsibleTrigger className="group flex items-center gap-1.5 text-xs font-medium text-muted-foreground hover:text-foreground">
                <ChevronDown className="size-3.5 transition-transform group-data-[state=closed]:-rotate-90" />
                Advanced
              </CollapsibleTrigger>
              <CollapsibleContent className="pt-3">
                <Field
                  label="Graded answers a decision needs to move"
                  htmlFor="rsi-min-answers"
                  error={answersError}
                  hint="Fewer moves sooner, on less evidence."
                >
                  <Input
                    id="rsi-min-answers"
                    type="number"
                    min={1}
                    max={1000}
                    value={minAnswers}
                    onChange={(event) => setMinAnswers(event.target.value)}
                    className="w-28 tabular"
                  />
                </Field>
              </CollapsibleContent>
            </Collapsible>
            <Button
              onClick={() => void run()}
              disabled={
                !writable || !status.engine.ready || running || starting || Boolean(answersError)
              }
              data-testid="rsi-run"
            >
              {running || starting ? <Loader2 className="animate-spin" /> : <Play />}
              {running ? 'Running…' : 'Run Self-Evolution'}
            </Button>
            <p className="-mt-2 text-xs text-muted-foreground">
              It reads Router Replay and proposes; it changes nothing until you accept.
            </p>
          </Card>
          <div className="flex min-w-0 flex-col gap-6">
            {running ? <RunningCard status={status} /> : null}
            {!running && status.run.state === 'failed' ? (
              <div data-testid="rsi-failed">
                <Alert tone="danger" title="The run failed">
                  {status.run.error}
                </Alert>
              </div>
            ) : null}
            {proposal ? (
              <ProposalCard
                proposal={proposal}
                goals={goals}
                writable={writable}
                busy={busy}
                onAccept={() => void decide('accept')}
                onReject={() => void decide('reject')}
              />
            ) : !running ? (
              <Card className="p-0">
                <EmptyState
                  icon={Sparkles}
                  tone="violet"
                  title="No runs yet"
                  description="Run Self-Evolution to see what the graded answers say about each decision of the recipe."
                />
              </Card>
            ) : null}
            {status.history.length ? (
              <section className="flex flex-col gap-2" aria-labelledby="rsi-history-title">
                <h2
                  id="rsi-history-title"
                  className="flex items-center gap-2 text-[13px] font-semibold"
                >
                  <History className="size-4 text-muted-foreground" />
                  History
                </h2>
                <ol className="overflow-hidden rounded-xl border border-border">
                  {status.history.slice(0, 8).map((entry) => (
                    <li
                      key={`${entry.at}-${entry.event}`}
                      className="flex items-start gap-3 border-b border-border px-3.5 py-2.5 last:border-0"
                    >
                      <StatusDot
                        tone={
                          entry.event === 'accepted'
                            ? 'success'
                            : entry.event === 'failed'
                              ? 'danger'
                              : entry.event === 'proposed'
                                ? 'info'
                                : 'neutral'
                        }
                        className="mt-1.5"
                      />
                      <span className="flex min-w-0 flex-1 flex-col">
                        <span className="text-[13px] font-medium">{historyTitle(entry)}</span>
                        {entry.summary ? (
                          <span className="truncate text-xs text-muted-foreground">
                            {entry.summary}
                          </span>
                        ) : null}
                      </span>
                      <span className="shrink-0 text-xs text-subtle-foreground">
                        {goalTitle(goals, entry.goal)} · {relativeTime(entry.at)}
                      </span>
                    </li>
                  ))}
                </ol>
              </section>
            ) : null}
          </div>
        </div>
      ) : null}
    </PageContainer>
  )
}
