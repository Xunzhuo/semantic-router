import type { CanonicalModelDeployment } from './configPageSupport'

/** The protocols a remote System One API speaks, as the Router's codecs name them. */
export type RemoteProtocol = 'vllm-sr/5.0' | 'systemone/0.2'
export type RemoteAuthMode = 'key' | 'header' | 'none' | 'stored'

export interface RemoteProtocolInfo {
  id: RemoteProtocol
  title: string
  summary: string
  supports: string[]
  lacks: string[]
  questionTypes: string[]
  modalities: string[]
}

export const REMOTE_PROTOCOLS: readonly RemoteProtocolInfo[] = [
  {
    id: 'vllm-sr/5.0',
    title: 'vLLM-SR native',
    summary: 'What vllm-sr serve and the model runtime speak.',
    supports: [
      'A request’s questions in one batch call',
      'Presets such as jailbreak and pii',
      'Set and span questions',
      'Images and video',
      'The model’s card, read from its listing',
    ],
    lacks: [],
    questionTypes: ['choice', 'noul', 'score', 'box', 'track', 'set', 'span'],
    modalities: ['text', 'image', 'video'],
  },
  {
    id: 'systemone/0.2',
    title: 'System One standard',
    summary: 'The published API that hosted System One services follow.',
    supports: ['Choice, noul, score and box questions', 'Text and images'],
    lacks: [
      'One call per request, so a stage’s questions go in several calls',
      'No presets, set or span questions, or video: rules that need them won’t load against it',
    ],
    questionTypes: ['choice', 'noul', 'score', 'box'],
    modalities: ['text', 'image'],
  },
]

export const TIMEOUT_CHOICES: readonly { value: number; label: string }[] = [
  { value: 1000, label: '1 s' },
  { value: 3000, label: '3 s' },
  { value: 6000, label: '6 s' },
  { value: 10000, label: '10 s' },
  { value: 30000, label: '30 s' },
  { value: 60000, label: '60 s' },
]

export const DEFAULT_REMOTE_TIMEOUT_MS = 3000

/** A deployment's protocol: vLLM-SR's own for any vllm-sr schema, else the standard, which a deployment that names none speaks. */
export function remoteProtocol(id: string | undefined): RemoteProtocolInfo {
  return id?.startsWith('vllm-sr/') ? REMOTE_PROTOCOLS[0] : REMOTE_PROTOCOLS[1]
}

const QUESTION_TITLES: Record<string, string> = {
  choice: 'Choice',
  noul: 'Noul',
  score: 'Score',
  box: 'Box',
  track: 'Track',
  set: 'Set',
  span: 'Span',
}

export function questionTypeTitle(type: string): string {
  return QUESTION_TITLES[type] ?? type
}

export interface RemoteConnectionForm {
  endpoint: string
  protocol: RemoteProtocol
  /** systemone/0.2 only: send an object state as its JSON text. */
  stateText: boolean
  timeoutMs: number
  authMode: RemoteAuthMode
  key: string
  header: string
  prefix: string
  /** The saved deployment whose stored key a stored-mode call takes. */
  deployment?: string
}

export function emptyRemoteForm(): RemoteConnectionForm {
  return {
    endpoint: '',
    protocol: 'vllm-sr/5.0',
    stateText: false,
    timeoutMs: DEFAULT_REMOTE_TIMEOUT_MS,
    authMode: 'key',
    key: '',
    header: 'Ocp-Apim-Subscription-Key',
    prefix: '',
  }
}

/** The connection as the Dashboard's remote System One API endpoints take it. */
export function remoteConnectionBody(form: RemoteConnectionForm) {
  const auth =
    form.authMode === 'none'
      ? { mode: 'none' }
      : form.authMode === 'stored'
        ? { mode: 'stored' }
        : form.authMode === 'header'
          ? {
              mode: 'key',
              key: form.key.trim(),
              header: form.header.trim(),
              prefix: form.prefix.trim(),
            }
          : { mode: 'key', key: form.key.trim() }
  return {
    endpoint: form.endpoint.trim(),
    schema: form.protocol,
    ...(form.protocol === 'systemone/0.2' && form.stateText ? { deviations: ['state_text'] } : {}),
    timeout_ms: form.timeoutMs,
    auth,
    ...(form.authMode === 'stored' && form.deployment ? { deployment: form.deployment } : {}),
  }
}

/** Why the connection's fields can't be sent yet, by field; empty when they can. */
export function remoteFormErrors(form: RemoteConnectionForm): Partial<Record<string, string>> {
  const errors: Partial<Record<string, string>> = {}
  const endpoint = form.endpoint.trim()
  if (!endpoint) errors.endpoint = 'Enter the URL the Router sends questions to.'
  else if (!/^https?:\/\/[^\s/]+/i.test(endpoint))
    errors.endpoint =
      'Use an http:// or https:// URL, such as https://api.example.com/v1/systemone.'
  if ((form.authMode === 'key' || form.authMode === 'header') && !form.key.trim())
    errors.key = 'Enter the API key, or choose no authentication.'
  if (form.authMode === 'header' && !/^[A-Za-z0-9!#$%&'*+.^_`|~-]{1,64}$/.test(form.header.trim()))
    errors.header = 'Enter the header the gateway reads the key from.'
  return errors
}

export interface RemoteModel {
  id: string
  description?: string
  question_types?: string[]
  presets?: string[]
  modalities?: string[]
  max_input_tokens?: number
  card: boolean
}

export interface RemoteModelsResponse {
  models: RemoteModel[]
  listed: boolean
  message?: string
  latency_ms: number
}

export interface RemoteTestAnswer {
  name: string
  type: 'choice' | 'noul'
  question: string
  choice?: string
  noul?: number
  confidence?: number
  probabilities?: Record<string, number>
  skipped?: string
  error?: string
}

export interface RemoteTestResponse {
  model: string
  schema: string
  state: string
  answers: RemoteTestAnswer[]
  latency_ms: number
  passed: boolean
}

/** A remote API's error, with the code that says which field it is about. */
export class RemoteConnectError extends Error {
  constructor(
    message: string,
    readonly code: string,
  ) {
    super(message)
  }
}

export async function postRemote<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(body),
  })
  if (response.ok) return (await response.json()) as T
  const text = await response.text()
  let message = `HTTP ${response.status}`
  let code = 'http_error'
  try {
    const parsed = JSON.parse(text) as { error?: unknown; message?: unknown }
    if (typeof parsed.message === 'string') message = parsed.message
    if (typeof parsed.error === 'string') code = parsed.error
  } catch {
    if (text.trim()) message = text.trim()
  }
  throw new RemoteConnectError(message, code)
}

export interface RemoteSaveResult {
  status: string
  message?: string
  warnings?: { code?: string; field?: string; message?: string }[]
}

/** Saves a connection as a systemone deployment; the server validates and applies it. */
export function saveRemoteDeployment(body: Record<string, unknown>): Promise<RemoteSaveResult> {
  return postRemote<RemoteSaveResult>('/api/decision-model/remote', body)
}

/** The form field an error is about, to mark it. */
export function remoteErrorField(
  code: string,
): 'endpoint' | 'key' | 'header' | 'model' | 'name' | null {
  switch (code) {
    case 'invalid_endpoint':
    case 'restricted_endpoint':
    case 'unresolved_endpoint':
    case 'external_unreachable':
    case 'not_found':
      return 'endpoint'
    case 'credential_refused':
    case 'key_required':
    case 'invalid_key':
      return 'key'
    case 'invalid_header':
    case 'invalid_prefix':
      return 'header'
    case 'model_required':
      return 'model'
    case 'invalid_name':
    case 'name_taken':
      return 'name'
    default:
      return null
  }
}

/** A deployment name from the model's name that no other deployment takes. */
export function remoteDeploymentName(model: string, taken: ReadonlySet<string>): string {
  const stem =
    `remote-${model.split('/').pop() ?? model}`
      .toLowerCase()
      .replace(/[^a-z0-9._-]+/g, '-')
      .replace(/-+/g, '-')
      .replace(/^-|-$/g, '')
      .slice(0, 56) || 'remote-decider'
  let name = stem
  for (let suffix = 2; taken.has(name); suffix++) name = `${stem}-${suffix}`
  return name
}

export function percent(value: number | undefined): string {
  return value === undefined ? '—' : `${Math.round(value * 100)}%`
}

/** One line that says what an answer was. */
export function remoteAnswerSummary(answer: RemoteTestAnswer): string {
  if (answer.skipped) return 'Not asked'
  if (answer.error) return 'No answer'
  if (answer.type === 'choice') return `${answer.choice} · ${percent(answer.confidence)}`
  return `${percent(answer.noul)} yes`
}

export function formatLatency(ms: number): string {
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)} s`
}

/** The host a remote endpoint names, for labels. */
export function remoteHost(endpoint: string | undefined): string {
  if (!endpoint) return ''
  try {
    return new URL(endpoint).host
  } catch {
    return endpoint
  }
}

/** How a saved deployment authenticates, in words that never show the key. */
export function remoteAuthLabel(deployment: CanonicalModelDeployment | undefined): string {
  const auth = deployment?.auth
  if (!auth) return 'No key'
  if (auth.credential === 'delegated') return 'Each user’s own credential'
  if (auth.api_key_file || auth.api_key_env)
    return auth.header
      ? `Key stored in this instance, sent in ${auth.header}`
      : 'Key stored in this instance'
  return 'No key'
}

/** The question types a saved deployment answers, as declared; null when the API's card says. */
export function declaredRemoteTypes(
  deployment: CanonicalModelDeployment | undefined,
): string[] | null {
  return deployment?.capabilities?.question_types?.length
    ? [...deployment.capabilities.question_types]
    : null
}
