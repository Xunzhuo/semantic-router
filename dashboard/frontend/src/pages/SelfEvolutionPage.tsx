import { useCallback, useEffect, useState, type ReactNode } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Check,
  CircleCheck,
  CircleDashed,
  ListTree,
  Loader2,
  Play,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react'
import {
  Alert,
  Button,
  Field,
  IconTile,
  Input,
  MiniBar,
  PageContainer,
  PageHeader,
  Section,
  Segmented,
  Skeleton,
  toast,
} from '../ui'
import { useAuthUser } from '../contexts/AuthContext'
import { useReadonly } from '../contexts/ReadonlyContext'
import { canDeployConfig } from '../utils/accessControl'
import { readDecisionModelApplyResult } from './decisionModelManagement'
import {
  ChangeRow,
  HistoryTimeline,
  RunProgress,
  ShadowPanel,
  StaysTable,
  SummaryCell,
  SummaryStrip,
  type ShadowDraft,
} from './SelfEvolutionParts'
import {
  RESULT_TITLES,
  changeKey,
  checksSummary,
  goalTitle,
  openChecks,
  relativeTime,
  splitDecisions,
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

/** A change's key in words: implement, or implement's revert. */
function changeLabel(key: string): string {
  return key.startsWith('revert:') ? `${key.slice('revert:'.length)}’s revert` : key
}

async function post(path: string, body: unknown): Promise<Response> {
  return fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(body),
  })
}

function EmptyLine({
  icon: Icon,
  children,
  action,
  testId,
}: {
  icon: typeof Sparkles
  children: ReactNode
  action?: ReactNode
  testId?: string
}) {
  return (
    <div
      className="flex flex-wrap items-center gap-3 rounded-xl border border-dashed border-border px-4 py-3.5 text-[13px] text-muted-foreground"
      data-testid={testId}
    >
      <Icon className="size-4 shrink-0 text-subtle-foreground" />
      <span className="min-w-0 flex-1">{children}</span>
      {action}
    </div>
  )
}

export default function SelfEvolutionPage() {
  const user = useAuthUser()
  const navigate = useNavigate()
  const { isReadonly } = useReadonly()
  const [status, setStatus] = useState<RSIStatus | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [goal, setGoal] = useState('balanced')
  const [minAnswers, setMinAnswers] = useState('8')
  const [advanced, setAdvanced] = useState(false)
  const [starting, setStarting] = useState(false)
  const [busy, setBusy] = useState<string | null>(null)
  const [savingShadow, setSavingShadow] = useState(false)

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
  // A run reports its phases each second; checks after Accept move as answers get graded.
  const watching = Boolean(status?.evaluating) || openChecks(status?.evaluation?.checks).length > 0
  useEffect(() => {
    if (!running && !watching) return
    const timer = window.setInterval(() => void refresh(), running ? 1000 : 10000)
    return () => window.clearInterval(timer)
  }, [running, watching, refresh])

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

  const decide = async (decision: 'accept' | 'reject', decisions?: string[]) => {
    if (!status?.proposal) return
    setBusy(decisions?.length === 1 ? decisions[0] : '*')
    try {
      const response = await post(`/api/rsi/${decision}`, {
        id: status.proposal.id,
        ...(decisions ? { decisions } : {}),
      })
      if (decision === 'accept') {
        const applied = await readDecisionModelApplyResult(response)
        toast.success(decisions?.length === 1 ? `Accepted: ${changeLabel(decisions[0])}` : 'Accepted', {
          description:
            applied.status === 'success'
              ? 'The Router took the change. Its check starts with the next graded answers.'
              : applied.message,
        })
      } else {
        if (!response.ok) throw new Error(await readError(response))
        toast.success(decisions?.length === 1 ? `Rejected: ${changeLabel(decisions[0])}` : 'Rejected', {
          description: 'The recipe stays as it is.',
        })
      }
    } catch (cause) {
      toast.error(
        decision === 'accept' ? 'The change wasn’t applied' : 'The change wasn’t rejected',
        { description: cause instanceof Error ? cause.message : undefined },
      )
    } finally {
      setBusy(null)
      void refresh()
    }
  }

  const applyShadow = async (draft: ShadowDraft) => {
    setSavingShadow(true)
    try {
      const response = await post('/api/rsi/shadow', {
        enabled: draft.enabled,
        sample_rate: Number(draft.rate) / 100,
        daily_cap: Number(draft.cap),
      })
      const applied = await readDecisionModelApplyResult(response)
      toast.success(draft.enabled ? 'Shadow answers on' : 'Shadow answers off', {
        description: applied.status === 'success' ? 'The Router took the change.' : applied.message,
      })
    } catch (cause) {
      toast.error('Shadow answers didn’t change', {
        description: cause instanceof Error ? cause.message : undefined,
      })
    } finally {
      setSavingShadow(false)
      void refresh()
    }
  }

  if (!status && !loadError) {
    return (
      <PageContainer width="narrow">
        <div className="flex flex-col gap-4">
          <Skeleton className="h-12 w-80" />
          <Skeleton className="h-20 w-full" />
          <Skeleton className="h-64 w-full" />
        </div>
      </PageContainer>
    )
  }

  const goals = status?.goals ?? []
  const proposal = status?.proposal
  const result = proposal?.result
  const ladder = result?.ladder ?? []
  const { moving, staying } = splitDecisions(result)
  const evaluation = status?.evaluation
  const evidence = evaluation?.evidence ?? result?.evidence
  const undecided = moving.filter(
    (decision) => (proposal?.states?.[changeKey(decision)]?.state ?? 'proposed') === 'proposed',
  )
  const checks = openChecks(evaluation?.checks)
  const others = result?.others
  const selectedGoal = goals.find((item) => item.id === goal)

  return (
    <PageContainer width="narrow">
      <PageHeader
        icon={<IconTile icon={Sparkles} tone="violet" size="lg" />}
        title="Self-Evolution"
        description="Tunes where each decision of your recipe starts on its model ladder, from graded answers in Router Replay. Nothing changes until you accept, and every accepted change is checked."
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
        <div className="flex flex-col gap-8">
          <div className="flex flex-col gap-3">
            <SummaryStrip>
              <SummaryCell
                label="Recipe"
                value={status.recipe?.title ?? 'No active recipe'}
                sub={
                  evaluation?.tunable
                    ? `${evaluation.tunable} decisions on its ladder`
                    : status.recipe
                      ? `${status.recipe.decisions} decisions`
                      : undefined
                }
                testId="rsi-summary-recipe"
              />
              <SummaryCell
                label="Graded"
                value={
                  evidence ? (
                    `${evidence.graded} of ${evidence.records}`
                  ) : (
                    <Skeleton className="h-5 w-16" />
                  )
                }
                sub={evidence ? 'answers graded' : 'Counting answers…'}
                testId="rsi-summary-graded"
              >
                {evidence?.records ? (
                  <MiniBar
                    value={evidence.graded}
                    max={evidence.records}
                    tone="green"
                    className="h-1"
                  />
                ) : null}
              </SummaryCell>
              <SummaryCell
                label="Last run"
                value={proposal ? relativeTime(proposal.created_at) : 'Not run yet'}
                sub={
                  proposal && result
                    ? `${goalTitle(goals, proposal.goal)} · ${
                        result.status === 'proposed'
                          ? `${result.changes?.length ?? 0} ${
                              result.changes?.length === 1 ? 'change' : 'changes'
                            } proposed`
                          : RESULT_TITLES[result.status].toLowerCase()
                      }`
                    : 'Run it once answers are graded'
                }
                testId="rsi-summary-run"
              />
              <SummaryCell
                label="Checks after Accept"
                value={checks.length ? checksSummary(checks) : 'None in progress'}
                sub={
                  checks.length
                    ? checks.map((check) => check.decision).join(', ')
                    : 'Each accepted change is checked'
                }
                testId="rsi-summary-checks"
              />
            </SummaryStrip>

            <div
              className="flex flex-col gap-3 rounded-xl border border-border bg-card p-4"
              data-testid="rsi-form"
            >
              <div className="flex flex-wrap items-center gap-3">
                <span className="text-[13px] font-medium">Goal</span>
                <Segmented
                  aria-label="Goal"
                  value={goal}
                  onValueChange={setGoal}
                  options={goals.map((option) => ({ value: option.id, label: option.title }))}
                />
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => setAdvanced(!advanced)}
                  aria-expanded={advanced}
                >
                  <SlidersHorizontal /> Advanced
                </Button>
                <Button
                  className="ml-auto"
                  onClick={() => void run()}
                  disabled={
                    !writable ||
                    !status.engine.ready ||
                    running ||
                    starting ||
                    Boolean(answersError)
                  }
                  data-testid="rsi-run"
                >
                  {running || starting ? <Loader2 className="animate-spin" /> : <Play />}
                  {running ? 'Running…' : 'Run'}
                </Button>
              </div>
              <p className="text-xs text-muted-foreground">
                {selectedGoal?.summary} A decision moves on at least {answersError ? 8 : answers}{' '}
                graded answers at its start; the run only proposes.
              </p>
              {advanced ? (
                <Field
                  label="Graded answers a decision needs to move"
                  htmlFor="rsi-min-answers"
                  error={answersError}
                  hint="Fewer moves sooner, on less evidence. An accepted move is checked at this many answers, then twice and three times as many."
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
              ) : null}
              {running ? <RunProgress run={status.run} /> : null}
              {!running && status.run.state === 'failed' ? (
                <p className="text-xs text-destructive" data-testid="rsi-failed">
                  {status.run.error}
                </p>
              ) : null}
            </div>
          </div>

          <Section
            title="Proposed changes"
            description={
              proposal
                ? `From the run ${relativeTime(proposal.created_at)} (${goalTitle(goals, proposal.goal)}). Accept or reject each one; an accepted change goes through the Router’s check, as any save does.`
                : 'A run proposes where decisions should start; nothing changes until you accept.'
            }
            actions={
              undecided.length > 1 ? (
                <Button
                  size="sm"
                  onClick={() => void decide('accept')}
                  disabled={!writable || busy !== null}
                  data-testid="rsi-accept-all"
                >
                  {busy === '*' ? <Loader2 className="animate-spin" /> : <Check />} Accept all
                </Button>
              ) : null
            }
          >
            <div data-testid="rsi-result">
              {moving.length ? (
                <ul className="divide-y divide-border overflow-hidden rounded-xl border border-border bg-card">
                  {moving.map((decision, index) => {
                    const key = changeKey(decision)
                    const state = proposal?.states?.[key]
                    return (
                      <ChangeRow
                        key={key}
                        decision={decision}
                        change={result?.changes?.find((change) => changeKey(change) === key)}
                        ladder={ladder}
                        state={state?.state ?? 'proposed'}
                        invalid={state?.invalid}
                        at={state?.at}
                        writable={writable}
                        busy={busy === key || busy === '*'}
                        index={index}
                        onAccept={() => void decide('accept', [key])}
                        onReject={() => void decide('reject', [key])}
                      />
                    )
                  })}
                </ul>
              ) : result ? (
                <EmptyLine
                  icon={result.status === 'no_change' ? CircleCheck : CircleDashed}
                  testId="rsi-result-empty"
                >
                  {result.status === 'not_enough_evidence'
                    ? `Not enough graded answers yet: a decision needs ${result.goal?.min_answers ?? 8} at its start to move.`
                    : result.summary}
                </EmptyLine>
              ) : evidence && !evidence.graded ? (
                <EmptyLine
                  icon={CircleDashed}
                  testId="rsi-empty"
                  action={
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => navigate('/observe/requests')}
                    >
                      <ListTree /> Requests
                    </Button>
                  }
                >
                  No graded answers yet: grades come from thumbs up or down in the Playground, and
                  from graders and harnesses through the Router’s outcome API.
                </EmptyLine>
              ) : (
                <EmptyLine icon={Sparkles} testId="rsi-empty">
                  No run yet: Run reads the graded answers and proposes where each decision should
                  start.
                </EmptyLine>
              )}
            </div>
          </Section>

          {staying.length ? (
            <Section
              title="Decisions that stay"
              description="Each with its graded answers at its start against what a move needs."
            >
              <StaysTable decisions={staying} ladder={ladder} />
              {others?.moving ? (
                <p className="text-xs text-muted-foreground">
                  {others.moving} more {others.moving === 1 ? 'decision moves' : 'decisions move'}{' '}
                  along the ladder by itself (escalate, faster and the like), so Self-Evolution
                  leaves {others.moving === 1 ? 'it' : 'them'} alone.
                </p>
              ) : null}
            </Section>
          ) : null}

          {status.shadow ? (
            <ShadowPanel
              key={`${status.shadow.enabled}-${status.shadow.sample_rate}-${status.shadow.daily_cap}`}
              shadow={status.shadow}
              writable={writable}
              saving={savingShadow}
              onApply={(draft) => void applyShadow(draft)}
            />
          ) : null}

          <Section title="History">
            {status.history.length ? (
              <HistoryTimeline history={status.history} />
            ) : (
              <EmptyLine icon={CircleDashed} testId="rsi-history-empty">
                Nothing yet: runs, the changes you accept or reject, and their checks show here.
              </EmptyLine>
            )}
          </Section>
        </div>
      ) : null}
    </PageContainer>
  )
}
