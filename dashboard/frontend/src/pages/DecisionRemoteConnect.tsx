import { useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import {
  ArrowLeft,
  ArrowRight,
  Check,
  CircleCheck,
  CircleX,
  Globe,
  KeyRound,
  Loader2,
  Lock,
  Minus,
  Play,
  Plug,
  Save,
  ShieldCheck,
  Timer,
} from 'lucide-react'
import {
  Alert,
  Badge,
  Button,
  Checkbox,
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
  KeyValueGrid,
  LogoMark,
  RadioGroup,
  RadioGroupItem,
  Segmented,
  cn,
} from '../ui'
import type { CanonicalModelDeployment } from './configPageSupport'
import { CapabilityChips, ModalityIcons } from './DecisionModelChips'
import { questionTypeLabel } from './decisionQuestionTypes'
import type { DecisionRuntimeConsumer } from './decisionRuntimeDeployment'
import {
  REMOTE_PROTOCOLS,
  RemoteConnectError,
  TIMEOUT_CHOICES,
  emptyRemoteForm,
  formatLatency,
  percent,
  postRemote,
  questionTypeTitle,
  remoteConnectionBody,
  remoteDeploymentName,
  remoteAuthLabel,
  remoteErrorField,
  remoteFormErrors,
  remoteHost,
  remoteProtocol,
  type RemoteConnectionForm,
  type RemoteModel,
  type RemoteModelsResponse,
  type RemoteProtocolInfo,
  type RemoteTestResponse,
} from './decisionRemoteSupport'

export type RemoteBinding = 'default' | 'signals' | 'none'

export interface RemoteSaved {
  name: string
  binding: RemoteBinding
  consumerIds: string[]
  questionTypes: string[]
}

const STEPS = ['Connection', 'Model and test', 'Use it'] as const
const MODELS_PATH = '/api/decision-model/remote/models'
const TEST_PATH = '/api/decision-model/remote/test'

export function ProtocolMark({
  protocol,
  size = 'md',
}: {
  protocol: RemoteProtocolInfo
  size?: 'sm' | 'md'
}) {
  return protocol.id === 'vllm-sr/5.0' ? (
    <span
      className={cn(
        'grid shrink-0 place-items-center rounded-lg border border-border bg-surface shadow-xs',
        size === 'md' ? 'size-9' : 'size-7',
      )}
    >
      <LogoMark size={size === 'md' ? 18 : 14} />
    </span>
  ) : (
    <IconTile icon={Globe} tone="teal" size={size} />
  )
}

function StepPills({ step, done }: { step: number; done: boolean[] }) {
  return (
    <ol className="flex flex-wrap items-center gap-1.5" aria-label="Connection steps">
      {STEPS.map((label, index) => (
        <li key={label} className="flex items-center gap-1.5">
          <span
            aria-current={step === index ? 'step' : undefined}
            data-state={done[index] ? 'complete' : step === index ? 'current' : 'upcoming'}
            className={cn(
              'inline-flex h-7 items-center gap-1.5 rounded-full border pl-1 pr-2.5 text-xs font-medium transition-colors',
              step === index
                ? 'border-primary/40 bg-primary-soft text-foreground'
                : 'border-border text-muted-foreground',
            )}
          >
            <span
              className={cn(
                'grid size-5 place-items-center rounded-full text-[10.5px] font-semibold tabular',
                done[index]
                  ? 'bg-success text-white'
                  : step === index
                    ? 'bg-primary text-primary-foreground'
                    : 'bg-secondary text-muted-foreground',
              )}
            >
              {done[index] ? <Check className="size-3" /> : index + 1}
            </span>
            {label}
          </span>
          {index < STEPS.length - 1 ? <span className="h-px w-4 bg-border" aria-hidden /> : null}
        </li>
      ))}
    </ol>
  )
}

function ProtocolCard({ protocol, selected }: { protocol: RemoteProtocolInfo; selected: boolean }) {
  return (
    <label
      className={cn(
        'flex flex-col gap-3 rounded-xl border bg-card p-3.5 transition-[border-color,box-shadow]',
        selected
          ? 'border-primary shadow-[0_0_0_3px_var(--ring)]'
          : 'border-border hover:border-border-strong',
      )}
      data-testid={`remote-protocol-${protocol.id}`}
    >
      <span className="flex items-start gap-3">
        <ProtocolMark protocol={protocol} />
        <span className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="flex flex-wrap items-center gap-1.5">
            <span className="text-[13.5px] font-semibold">{protocol.title}</span>
            <Badge tone="outline" size="sm" className="font-mono">
              {protocol.id}
            </Badge>
          </span>
          <span className="text-xs text-muted-foreground">{protocol.summary}</span>
        </span>
        <RadioGroupItem value={protocol.id} aria-label={protocol.title} className="mt-0.5" />
      </span>
      <ul className="flex flex-col gap-1 border-t border-border pt-2.5 text-xs">
        {protocol.supports.map((item) => (
          <li key={item} className="flex items-start gap-1.5">
            <Check className="mt-0.5 size-3.5 shrink-0 text-success" />
            <span>{item}</span>
          </li>
        ))}
        {protocol.lacks.map((item) => (
          <li key={item} className="flex items-start gap-1.5 text-muted-foreground">
            <Minus className="mt-0.5 size-3.5 shrink-0" />
            <span>{item}</span>
          </li>
        ))}
      </ul>
    </label>
  )
}

/** A test's answers: the request, each question with its answer, and the time the call took. */
export function RemoteTestResult({ result }: { result: RemoteTestResponse }) {
  const protocol = remoteProtocol(result.schema)
  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, ease: [0.16, 1, 0.3, 1] }}
      className={cn(
        'overflow-hidden rounded-xl border',
        result.passed ? 'border-success/40' : 'border-destructive/40',
      )}
      data-testid="remote-test-result"
    >
      <div
        className={cn(
          'flex flex-wrap items-center gap-2 border-b px-3.5 py-2.5',
          result.passed
            ? 'border-success/30 bg-success-soft/60'
            : 'border-destructive/30 bg-destructive-soft/60',
        )}
      >
        {result.passed ? (
          <CircleCheck className="size-4 text-success" />
        ) : (
          <CircleX className="size-4 text-destructive-foreground" />
        )}
        <span className="text-[13px] font-semibold">
          {result.passed ? 'Answered' : 'Some answers are missing'}
        </span>
        <span className="font-mono text-xs text-muted-foreground">{result.model}</span>
        <span className="ml-auto flex items-center gap-1.5">
          <Badge tone="outline" size="sm">
            <Timer />
            {formatLatency(result.latency_ms)}
          </Badge>
          <Badge tone="outline" size="sm" className="font-mono">
            {protocol.id}
          </Badge>
        </span>
      </div>
      <div className="flex flex-col gap-3 px-3.5 py-3">
        <blockquote className="rounded-lg bg-surface-subtle px-3 py-2 text-[12.5px] leading-5 text-muted-foreground">
          “{result.state}”
        </blockquote>
        {result.answers.map((answer) => (
          <div
            key={answer.name}
            className="flex flex-col gap-1.5"
            data-testid={`remote-answer-${answer.name}`}
          >
            <div className="flex items-baseline gap-2">
              <Badge tone="violet" size="sm">
                {questionTypeLabel(answer.type)}
              </Badge>
              <span className="text-[13px] font-medium">{answer.question}</span>
            </div>
            {answer.skipped ? (
              <p className="text-xs text-muted-foreground">{answer.skipped}</p>
            ) : answer.error ? (
              <p className="text-xs text-destructive-foreground">{answer.error}</p>
            ) : answer.type === 'choice' ? (
              <ul className="flex flex-col gap-1">
                {Object.entries(answer.probabilities ?? {})
                  .sort((left, right) => right[1] - left[1])
                  .map(([key, probability]) => (
                    <li
                      key={key}
                      className="grid grid-cols-[88px_minmax(0,1fr)_44px] items-center gap-2 text-xs"
                    >
                      <span
                        className={cn(
                          'truncate font-mono',
                          key === answer.choice
                            ? 'font-semibold text-foreground'
                            : 'text-muted-foreground',
                        )}
                      >
                        {key}
                      </span>
                      <span className="h-1.5 overflow-hidden rounded-full bg-secondary">
                        <motion.span
                          className={cn(
                            'block h-full rounded-full',
                            key === answer.choice ? 'bg-primary' : 'bg-muted-foreground/40',
                          )}
                          initial={{ width: 0 }}
                          animate={{ width: `${Math.round(probability * 100)}%` }}
                          transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
                        />
                      </span>
                      <span className="text-right tabular text-muted-foreground">
                        {percent(probability)}
                      </span>
                    </li>
                  ))}
              </ul>
            ) : (
              <div className="grid grid-cols-[88px_minmax(0,1fr)_44px] items-center gap-2 text-xs">
                <span className="font-mono font-semibold">
                  {(answer.noul ?? 0) >= 0.5 ? 'yes' : 'no'}
                </span>
                <span className="h-1.5 overflow-hidden rounded-full bg-secondary">
                  <motion.span
                    className="block h-full rounded-full bg-chart-3"
                    initial={{ width: 0 }}
                    animate={{ width: `${Math.round((answer.noul ?? 0) * 100)}%` }}
                    transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
                  />
                </span>
                <span className="text-right tabular text-muted-foreground">
                  {percent(answer.noul)}
                </span>
              </div>
            )}
          </div>
        ))}
        <p className="flex items-center gap-1.5 text-[11.5px] text-subtle-foreground">
          <ShieldCheck className="size-3.5" />
          Asked through the Router’s own {protocol.title} client, as a signal asks it.
        </p>
      </div>
    </motion.div>
  )
}

/** A saved remote deployment's connection, and a test of it with its stored key. */
export function RemoteConnectionDetails({
  name,
  deployment,
  questionTypes,
}: {
  name: string
  deployment: CanonicalModelDeployment
  questionTypes: readonly string[] | null
}) {
  const [testing, setTesting] = useState(false)
  const [result, setResult] = useState<RemoteTestResponse | null>(null)
  const [failure, setFailure] = useState<string | null>(null)
  const protocol = remoteProtocol(deployment.schema)
  const keyed = Boolean(deployment.auth?.api_key_file || deployment.auth?.api_key_env)
  const delegated = deployment.auth?.credential === 'delegated'
  const testNow = async () => {
    setTesting(true)
    setFailure(null)
    setResult(null)
    try {
      setResult(
        await postRemote<RemoteTestResponse>(TEST_PATH, {
          endpoint: deployment.endpoint,
          schema: protocol.id,
          ...(deployment.deviations?.length ? { deviations: deployment.deviations } : {}),
          ...(deployment.timeout_ms ? { timeout_ms: deployment.timeout_ms } : {}),
          auth: keyed ? { mode: 'stored' } : { mode: 'none' },
          ...(keyed ? { deployment: name } : {}),
          model: deployment.model,
          ...(questionTypes?.length ? { question_types: questionTypes } : {}),
        }),
      )
    } catch (cause) {
      setFailure(cause instanceof Error ? cause.message : 'The test failed.')
    } finally {
      setTesting(false)
    }
  }
  return (
    <section className="flex flex-col gap-3" data-testid="remote-connection-details">
      <div className="flex items-center gap-2">
        <ProtocolMark protocol={protocol} size="sm" />
        <div className="flex min-w-0 flex-1 flex-col">
          <span className="text-[13px] font-semibold">{protocol.title}</span>
          <span className="truncate font-mono text-xs text-muted-foreground">
            {deployment.endpoint}
          </span>
        </div>
        <Button
          variant="outline"
          size="sm"
          onClick={() => void testNow()}
          disabled={testing || delegated}
          data-testid="remote-test-now"
        >
          {testing ? <Loader2 className="animate-spin" /> : <Play />}
          {testing ? 'Asking…' : 'Test now'}
        </Button>
      </div>
      <KeyValueGrid
        items={[
          { label: 'Model', value: deployment.model ?? '—', mono: true },
          { label: 'Protocol', value: deployment.schema ?? 'systemone/0.2', mono: true },
          { label: 'Authentication', value: remoteAuthLabel(deployment) },
          {
            label: 'Timeout',
            value: deployment.timeout_ms ? formatLatency(deployment.timeout_ms) : 'Default',
          },
          ...(deployment.deviations?.length
            ? [{ label: 'Deviations', value: deployment.deviations.join(', '), mono: true }]
            : []),
        ]}
      />
      {delegated ? (
        <p className="text-xs text-muted-foreground">
          It answers with each user’s own credential, so test it from the Playground, which asks for
          one.
        </p>
      ) : null}
      {failure ? (
        <div role="alert">
          <Alert tone="danger" title="The test failed">
            {failure}
          </Alert>
        </div>
      ) : null}
      {result ? <RemoteTestResult result={result} /> : null}
    </section>
  )
}

function ModelOption({ model, protocol }: { model: RemoteModel; protocol: RemoteProtocolInfo }) {
  return (
    <label
      className="flex items-start gap-3 border-b border-border px-3.5 py-3 last:border-0 hover:bg-surface-subtle has-[[data-state=checked]]:bg-primary-soft/40"
      data-testid={`remote-model-${model.id}`}
    >
      <RadioGroupItem value={model.id} aria-label={model.id} className="mt-0.5" />
      <span className="flex min-w-0 flex-1 flex-col gap-1.5">
        <span className="flex flex-wrap items-center gap-2">
          <span className="truncate font-mono text-[12.5px] font-semibold">{model.id}</span>
          {model.card ? (
            <Badge tone="success" size="sm">
              Card from the API
            </Badge>
          ) : (
            <Badge tone="outline" size="sm">
              No card
            </Badge>
          )}
          {model.max_input_tokens ? (
            <span className="text-[11px] tabular text-subtle-foreground">
              {Math.round(model.max_input_tokens / 1024)}K input
            </span>
          ) : null}
        </span>
        {model.description ? (
          <span className="text-xs text-muted-foreground">{model.description}</span>
        ) : null}
        {model.card ? (
          <span className="flex flex-wrap items-center gap-2">
            <CapabilityChips supported={model.question_types ?? []} />
            <ModalityIcons modalities={model.modalities ?? []} />
          </span>
        ) : (
          <span className="text-[11.5px] text-subtle-foreground">
            The listing doesn’t say what it answers; you declare it below. {protocol.title} carries{' '}
            {protocol.questionTypes.map(questionTypeTitle).join(', ').toLowerCase()} questions.
          </span>
        )}
      </span>
    </label>
  )
}

export default function DecisionRemoteConnect({
  open,
  onOpenChange,
  takenNames,
  consumers,
  defaultDeployment,
  writable,
  onSave,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  takenNames: ReadonlySet<string>
  consumers: DecisionRuntimeConsumer[]
  defaultDeployment: string
  writable: boolean
  /** Saves the deployment, then binds it; resolves once both are done. */
  onSave: (body: Record<string, unknown>, saved: RemoteSaved) => Promise<void>
}) {
  const [step, setStep] = useState(0)
  const [form, setForm] = useState<RemoteConnectionForm>(emptyRemoteForm)
  const [submitted, setSubmitted] = useState(false)
  const [busy, setBusy] = useState<'connect' | 'test' | 'save' | null>(null)
  const [error, setError] = useState<{ message: string; field: string | null } | null>(null)
  const [listing, setListing] = useState<RemoteModelsResponse | null>(null)
  const [modelId, setModelId] = useState('')
  const [typedModel, setTypedModel] = useState('')
  const [declaredTypes, setDeclaredTypes] = useState<string[]>(['choice', 'noul', 'score'])
  const [declaredModalities, setDeclaredModalities] = useState<string[]>(['text'])
  const [test, setTest] = useState<RemoteTestResponse | null>(null)
  const [name, setName] = useState('')
  const [binding, setBinding] = useState<RemoteBinding>('default')
  const [signals, setSignals] = useState<string[]>([])
  const [wasOpen, setWasOpen] = useState(false)
  if (open && !wasOpen) {
    setWasOpen(true)
    setStep(0)
    setForm(emptyRemoteForm())
    setSubmitted(false)
    setBusy(null)
    setError(null)
    setListing(null)
    setModelId('')
    setTypedModel('')
    setTest(null)
    setName('')
    setBinding('default')
    setSignals([])
  }
  if (!open && wasOpen) setWasOpen(false)

  const protocol = remoteProtocol(form.protocol)
  const fieldErrors = remoteFormErrors(form)
  const listed = listing?.models.find((model) => model.id === modelId)
  const model = (listing?.listed && listing.models.length ? modelId : typedModel).trim()
  const questionTypes = listed?.card ? (listed.question_types ?? []) : declaredTypes
  const set = <K extends keyof RemoteConnectionForm>(field: K, value: RemoteConnectionForm[K]) => {
    setForm((current) => ({ ...current, [field]: value }))
    if (field !== 'timeoutMs') {
      setListing(null)
      setTest(null)
    }
    setError(null)
  }
  const fail = (cause: unknown) => {
    const code = cause instanceof RemoteConnectError ? cause.code : ''
    setError({
      message: cause instanceof Error ? cause.message : 'That didn’t work.',
      field: remoteErrorField(code),
    })
  }
  const fieldError = (field: string) =>
    (submitted ? fieldErrors[field] : undefined) ??
    (error?.field === field ? error.message : undefined)

  const connect = async () => {
    setSubmitted(true)
    if (Object.keys(fieldErrors).length) return
    setBusy('connect')
    setError(null)
    try {
      const result = await postRemote<RemoteModelsResponse>(MODELS_PATH, remoteConnectionBody(form))
      setListing(result)
      setModelId(result.models[0]?.id ?? '')
      setTest(null)
      setStep(1)
    } catch (cause) {
      fail(cause)
    } finally {
      setBusy(null)
    }
  }

  const runTest = async () => {
    if (!model) {
      setError({ message: 'Pick the model to test, or type its name.', field: 'model' })
      return
    }
    setBusy('test')
    setError(null)
    setTest(null)
    try {
      const result = await postRemote<RemoteTestResponse>(TEST_PATH, {
        ...remoteConnectionBody(form),
        model,
        question_types: questionTypes,
      })
      setTest(result)
      if (!name) setName(remoteDeploymentName(model, takenNames))
    } catch (cause) {
      fail(cause)
    } finally {
      setBusy(null)
    }
  }

  const compatible = consumers.filter(
    (consumer) => consumer.kind === 'question' && questionTypes.includes(consumer.questionType),
  )
  const trimmedName = name.trim()
  const nameError = !trimmedName
    ? 'Name the deployment.'
    : !/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(trimmedName)
      ? 'Use letters, digits, dots, dashes or underscores.'
      : takenNames.has(trimmedName)
        ? `${trimmedName} already exists. Pick another name.`
        : undefined
  const bindingError =
    binding === 'signals' && !signals.length
      ? 'Pick at least one signal, or choose Not yet.'
      : undefined

  const save = async () => {
    setSubmitted(true)
    if (nameError || bindingError || !test?.passed) return
    setBusy('save')
    setError(null)
    try {
      await onSave(
        {
          ...remoteConnectionBody(form),
          name: trimmedName,
          model,
          ...(listed?.card
            ? {}
            : { capabilities: { question_types: declaredTypes, modalities: declaredModalities } }),
        },
        {
          name: trimmedName,
          binding,
          consumerIds: binding === 'signals' ? signals : [],
          questionTypes,
        },
      )
      onOpenChange(false)
    } catch (cause) {
      fail(cause)
    } finally {
      setBusy(null)
    }
  }

  const done = [step > 0, step > 1 && Boolean(test?.passed), false]
  const toggle = (list: string[], value: string) =>
    list.includes(value) ? list.filter((item) => item !== value) : [...list, value]

  return (
    <Dialog
      open={open}
      onOpenChange={(value) => (busy === 'save' ? undefined : onOpenChange(value))}
    >
      <DialogContent
        size="xl"
        onOpenAutoFocus={(event) => event.preventDefault()}
        data-testid="remote-connect"
      >
        <DialogHeader className="gap-3 pb-4 pr-12">
          <div className="flex items-start gap-3.5">
            <IconTile icon={Plug} tone="violet" size="md" />
            <div className="flex min-w-0 flex-col gap-1">
              <DialogTitle>Connect a System One API</DialogTitle>
              <DialogDescription className="text-xs">
                Use a decision model that runs somewhere else, such as vllm-sr serve on another
                machine or a hosted System One service. The Router asks it the same questions it
                asks a model it runs.
              </DialogDescription>
            </div>
          </div>
          <StepPills step={step} done={done} />
        </DialogHeader>
        <DialogBody className="flex max-h-[calc(100vh-16rem)] min-h-[420px] flex-col gap-5 pb-5">
          {error && !error.field ? (
            <div role="alert">
              <Alert tone="danger" title="That didn’t work">
                {error.message}
              </Alert>
            </div>
          ) : null}
          <AnimatePresence mode="wait" initial={false}>
            <motion.div
              key={step}
              initial={{ opacity: 0, x: 8 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -8 }}
              transition={{ duration: 0.18 }}
              className="flex flex-col gap-5"
            >
              {step === 0 ? (
                <>
                  <Field
                    label="Endpoint"
                    htmlFor="remote-endpoint"
                    error={fieldError('endpoint')}
                    hint="The URL the Router posts questions to. Its models are listed beside it, at …/v1/models."
                  >
                    <Input
                      id="remote-endpoint"
                      value={form.endpoint}
                      onChange={(event) => set('endpoint', event.target.value)}
                      placeholder="https://api.example.com/v1/systemone"
                      className="font-mono text-[12.5px]"
                      autoComplete="off"
                      spellCheck={false}
                      aria-invalid={Boolean(fieldError('endpoint'))}
                    />
                  </Field>
                  <div className="flex flex-col gap-2">
                    <span className="text-[13px] font-medium">Protocol</span>
                    <RadioGroup
                      value={form.protocol}
                      onValueChange={(value) =>
                        set('protocol', value as RemoteConnectionForm['protocol'])
                      }
                      className="grid grid-cols-1 gap-3 md:grid-cols-2"
                      aria-label="Protocol"
                    >
                      {REMOTE_PROTOCOLS.map((item) => (
                        <ProtocolCard
                          key={item.id}
                          protocol={item}
                          selected={form.protocol === item.id}
                        />
                      ))}
                    </RadioGroup>
                    {form.protocol === 'systemone/0.2' ? (
                      <label className="flex items-start gap-2.5 rounded-lg border border-border px-3 py-2.5">
                        <Checkbox
                          checked={form.stateText}
                          onCheckedChange={(value) => set('stateText', value === true)}
                          aria-label="The API takes only text states"
                          className="mt-0.5"
                        />
                        <span className="flex flex-col gap-0.5">
                          <span className="text-[13px] font-medium">
                            The API takes only text states
                          </span>
                          <span className="text-xs text-muted-foreground">
                            Sends a structured state, such as an agent’s turn, as its JSON text.
                            Turn it on only if the API refuses object states.
                          </span>
                        </span>
                      </label>
                    ) : null}
                  </div>
                  <div className="flex flex-col gap-2">
                    <span className="text-[13px] font-medium">Authentication</span>
                    <Segmented
                      aria-label="Authentication"
                      value={form.authMode === 'stored' ? 'key' : form.authMode}
                      onValueChange={(value) =>
                        set('authMode', value as RemoteConnectionForm['authMode'])
                      }
                      options={[
                        { value: 'key', label: 'API key', icon: <KeyRound /> },
                        { value: 'header', label: 'Gateway header', icon: <Lock /> },
                        { value: 'none', label: 'None' },
                      ]}
                      className="self-start"
                    />
                    {form.authMode === 'none' ? (
                      <p className="text-xs text-muted-foreground">
                        For an API that takes no key, such as vllm-sr serve on a private network.
                      </p>
                    ) : (
                      <div
                        className={cn(
                          'grid grid-cols-1 gap-3',
                          form.authMode === 'header' && 'sm:grid-cols-[minmax(0,1fr)_140px]',
                        )}
                      >
                        {form.authMode === 'header' ? (
                          <>
                            <Field
                              label="Header"
                              htmlFor="remote-header"
                              error={fieldError('header')}
                            >
                              <Input
                                id="remote-header"
                                value={form.header}
                                onChange={(event) => set('header', event.target.value)}
                                className="font-mono text-[12.5px]"
                                autoComplete="off"
                                spellCheck={false}
                              />
                            </Field>
                            <Field label="Prefix" htmlFor="remote-prefix" optional>
                              <Input
                                id="remote-prefix"
                                value={form.prefix}
                                onChange={(event) => set('prefix', event.target.value)}
                                placeholder="none"
                                className="font-mono text-[12.5px]"
                                autoComplete="off"
                                spellCheck={false}
                              />
                            </Field>
                          </>
                        ) : null}
                        <Field
                          label="API key"
                          htmlFor="remote-key"
                          className="sm:col-span-full"
                          error={fieldError('key')}
                          hint={
                            <span className="flex items-center gap-1.5">
                              <Lock className="size-3" />
                              Stored as a secret in this instance and never shown again.
                              {form.authMode === 'header'
                                ? ` Sent as ${form.header.trim() || 'the header'}: ${form.prefix.trim() ? `${form.prefix.trim()} ` : ''}<key>, for gateways such as Azure API Management.`
                                : ' Sent as Authorization: Bearer <key>.'}
                            </span>
                          }
                        >
                          <Input
                            id="remote-key"
                            type="password"
                            value={form.key}
                            onChange={(event) => set('key', event.target.value)}
                            autoComplete="new-password"
                            spellCheck={false}
                            className="font-mono text-[12.5px]"
                            aria-invalid={Boolean(fieldError('key'))}
                          />
                        </Field>
                      </div>
                    )}
                  </div>
                  <Field
                    label="Timeout"
                    hint="Bounds one call. A question that runs out of time is left unknown, and the request is still routed."
                  >
                    <Segmented
                      aria-label="Timeout"
                      value={String(form.timeoutMs)}
                      onValueChange={(value) => set('timeoutMs', Number(value))}
                      options={TIMEOUT_CHOICES.map((choice) => ({
                        value: String(choice.value),
                        label: choice.label,
                      }))}
                      className="self-start"
                    />
                  </Field>
                </>
              ) : step === 1 && listing ? (
                <>
                  <div className="flex flex-wrap items-center gap-2 rounded-lg border border-border bg-surface-subtle px-3 py-2">
                    <ProtocolMark protocol={protocol} size="sm" />
                    <span className="font-mono text-[12.5px] font-medium">
                      {remoteHost(form.endpoint)}
                    </span>
                    <span className="text-xs text-muted-foreground">
                      {protocol.title} ·{' '}
                      {listing.listed
                        ? `lists ${listing.models.length} ${listing.models.length === 1 ? 'model' : 'models'}`
                        : 'lists no models'}{' '}
                      · {formatLatency(listing.latency_ms)}
                    </span>
                    <Button
                      variant="ghost"
                      size="xs"
                      className="ml-auto"
                      onClick={() => setStep(0)}
                    >
                      Change
                    </Button>
                  </div>
                  {listing.listed && listing.models.length ? (
                    <div className="flex flex-col gap-2">
                      <span className="text-[13px] font-medium">Model</span>
                      <RadioGroup
                        value={modelId}
                        onValueChange={(value) => {
                          setModelId(value)
                          setTest(null)
                        }}
                        className="gap-0 overflow-hidden rounded-xl border border-border"
                        aria-label="Model"
                      >
                        {listing.models.map((item) => (
                          <ModelOption key={item.id} model={item} protocol={protocol} />
                        ))}
                      </RadioGroup>
                    </div>
                  ) : (
                    <>
                      <Alert tone="neutral" title="No model list">
                        {listing.message}
                      </Alert>
                      <Field
                        label="Model"
                        htmlFor="remote-model"
                        error={error?.field === 'model' ? error.message : undefined}
                      >
                        <Input
                          id="remote-model"
                          value={typedModel}
                          onChange={(event) => {
                            setTypedModel(event.target.value)
                            setTest(null)
                          }}
                          placeholder="vendor/model"
                          className="font-mono text-[12.5px]"
                          autoComplete="off"
                          spellCheck={false}
                        />
                      </Field>
                    </>
                  )}
                  {!listed?.card ? (
                    <div className="flex flex-col gap-2.5 rounded-xl border border-dashed border-border-strong px-3.5 py-3">
                      <div className="flex flex-col gap-0.5">
                        <span className="text-[13px] font-medium">What it answers</span>
                        <span className="text-xs text-muted-foreground">
                          The API doesn’t describe the model, so the Router uses what you declare:
                          it asks only these question types and sends only these inputs.
                        </span>
                      </div>
                      <div className="flex flex-wrap gap-x-4 gap-y-2">
                        {protocol.questionTypes.map((type) => (
                          <label key={type} className="flex items-center gap-1.5 text-[13px]">
                            <Checkbox
                              checked={declaredTypes.includes(type)}
                              onCheckedChange={() => {
                                setDeclaredTypes((current) => toggle(current, type))
                                setTest(null)
                              }}
                              aria-label={`${questionTypeTitle(type)} questions`}
                            />
                            {questionTypeTitle(type)}
                          </label>
                        ))}
                        <span className="mx-1 h-5 w-px bg-border" aria-hidden />
                        {protocol.modalities.map((modality) => (
                          <label key={modality} className="flex items-center gap-1.5 text-[13px]">
                            <Checkbox
                              checked={declaredModalities.includes(modality)}
                              disabled={modality === 'text'}
                              onCheckedChange={() =>
                                setDeclaredModalities((current) => toggle(current, modality))
                              }
                              aria-label={`Reads ${modality}`}
                            />
                            Reads {modality}
                          </label>
                        ))}
                      </div>
                    </div>
                  ) : null}
                  <div className="flex flex-col gap-3">
                    <div className="flex items-center gap-3">
                      <div className="flex flex-col gap-0.5">
                        <span className="text-[13px] font-medium">Test question</span>
                        <span className="text-xs text-muted-foreground">
                          One choice and one noul question about a short request, asked as a signal
                          asks them.
                        </span>
                      </div>
                      <Button
                        className="ml-auto"
                        variant={test?.passed ? 'outline' : 'default'}
                        onClick={() => void runTest()}
                        disabled={busy !== null || !model}
                        data-testid="remote-run-test"
                      >
                        {busy === 'test' ? <Loader2 className="animate-spin" /> : <Play />}
                        {busy === 'test' ? 'Asking…' : test ? 'Ask again' : 'Run the test'}
                      </Button>
                    </div>
                    {test ? <RemoteTestResult result={test} /> : null}
                  </div>
                </>
              ) : step === 2 ? (
                <>
                  <Field
                    label="Deployment name"
                    htmlFor="remote-name"
                    error={
                      submitted ? nameError : error?.field === 'name' ? error.message : undefined
                    }
                    hint="How the configuration names it: the default and signals point at this name."
                  >
                    <Input
                      id="remote-name"
                      value={name}
                      onChange={(event) => setName(event.target.value)}
                      className="font-mono text-[12.5px]"
                      autoComplete="off"
                      spellCheck={false}
                    />
                  </Field>
                  <div className="flex flex-col gap-2">
                    <span className="text-[13px] font-medium">What it answers</span>
                    <RadioGroup
                      value={binding}
                      onValueChange={(value) => setBinding(value as RemoteBinding)}
                      className="grid grid-cols-1 gap-2 sm:grid-cols-3"
                      aria-label="What it answers"
                    >
                      {(
                        [
                          [
                            'default',
                            'Default decision model',
                            'Every question without a binding of its own.',
                          ],
                          ['signals', 'Specific signals', 'Only the System One signals you pick.'],
                          ['none', 'Not yet', 'Save it; bind it later from its row.'],
                        ] as const
                      ).map(([value, title, description]) => (
                        <label
                          key={value}
                          className={cn(
                            'flex gap-3 rounded-lg border bg-card px-3 py-2.5 transition-[border-color,box-shadow]',
                            binding === value
                              ? 'border-primary shadow-[0_0_0_3px_var(--ring)]'
                              : 'border-border hover:border-border-strong',
                          )}
                        >
                          <RadioGroupItem value={value} className="mt-0.5" />
                          <span className="flex flex-col gap-0.5">
                            <span className="text-[13px] font-medium">{title}</span>
                            <span className="text-xs text-muted-foreground">{description}</span>
                          </span>
                        </label>
                      ))}
                    </RadioGroup>
                    {binding === 'signals' ? (
                      <div className="overflow-hidden rounded-lg border border-border">
                        {compatible.length ? (
                          compatible.map((consumer) => (
                            <label
                              key={consumer.id}
                              className="flex items-center gap-3 border-b border-border px-3 py-2 last:border-0 hover:bg-surface-subtle"
                            >
                              <Checkbox
                                checked={signals.includes(consumer.id)}
                                onCheckedChange={() =>
                                  setSignals((current) => toggle(current, consumer.id))
                                }
                                aria-label={`${consumer.recipe ? `${consumer.recipe} · ` : ''}${consumer.name}`}
                              />
                              <span className="flex min-w-0 flex-1 items-center gap-1.5">
                                {consumer.recipe ? (
                                  <span className="shrink-0 text-xs text-subtle-foreground">
                                    {consumer.recipe} ·
                                  </span>
                                ) : null}
                                <span className="truncate font-mono text-[12.5px]">
                                  {consumer.name}
                                </span>
                              </span>
                              <Badge tone="outline" size="sm">
                                {questionTypeLabel(consumer.questionType)}
                              </Badge>
                              <span className="w-40 truncate text-right text-xs text-subtle-foreground">
                                now on {consumer.deployment || `${defaultDeployment} (default)`}
                              </span>
                            </label>
                          ))
                        ) : (
                          <p className="px-3 py-3 text-xs text-muted-foreground">
                            No System One signal asks a question type this model answers.
                          </p>
                        )}
                      </div>
                    ) : null}
                    {submitted && bindingError ? (
                      <p className="text-xs text-destructive-foreground">{bindingError}</p>
                    ) : null}
                  </div>
                  <Alert tone="info" title="Checked before it applies">
                    Saving writes a provider: systemone deployment and has the Router validate the
                    whole configuration before it applies. The key goes to this instance’s key
                    store, never into the configuration.
                    {binding === 'default'
                      ? ` Questions without a binding of their own move from ${defaultDeployment} to it.`
                      : binding === 'signals'
                        ? ' Only the signals you pick move to it.'
                        : ''}
                  </Alert>
                </>
              ) : null}
            </motion.div>
          </AnimatePresence>
          {!writable ? (
            <Alert tone="warning" title="Read-only access">
              Configuration write access is required to connect an API.
            </Alert>
          ) : null}
        </DialogBody>
        <DialogFooter className="justify-between">
          <Button
            variant="ghost"
            onClick={() => (step === 0 ? onOpenChange(false) : setStep(step - 1))}
            disabled={busy !== null}
          >
            {step === 0 ? null : <ArrowLeft />}
            {step === 0 ? 'Cancel' : 'Back'}
          </Button>
          {step === 0 ? (
            <Button
              onClick={() => void connect()}
              disabled={!writable || busy !== null}
              data-testid="remote-connect-next"
            >
              {busy === 'connect' ? <Loader2 className="animate-spin" /> : <Plug />}
              {busy === 'connect' ? 'Connecting…' : 'Connect'}
            </Button>
          ) : step === 1 ? (
            <Button
              onClick={() => setStep(2)}
              disabled={!test?.passed || busy !== null}
              data-testid="remote-model-next"
            >
              Continue
              <ArrowRight />
            </Button>
          ) : (
            <Button
              onClick={() => void save()}
              disabled={!writable || busy !== null}
              data-testid="remote-save"
            >
              {busy === 'save' ? <Loader2 className="animate-spin" /> : <Save />}
              {busy === 'save' ? 'Saving…' : binding === 'none' ? 'Save' : 'Save and bind'}
            </Button>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
