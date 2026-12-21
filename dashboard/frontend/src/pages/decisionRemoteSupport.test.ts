import { describe, expect, it } from 'vitest'
import {
  REMOTE_PROTOCOLS,
  emptyRemoteForm,
  remoteAnswerSummary,
  remoteAuthLabel,
  remoteConnectionBody,
  remoteDeploymentName,
  remoteErrorField,
  remoteFormErrors,
  remoteProtocol,
} from './decisionRemoteSupport'

describe('remote System One connection support', () => {
  it('says what each protocol carries, and only the standard lacks set and span questions', () => {
    const native = remoteProtocol('vllm-sr/5.0')
    const standard = remoteProtocol('systemone/0.2')
    expect(REMOTE_PROTOCOLS).toHaveLength(2)
    expect(native.questionTypes).toEqual(expect.arrayContaining(['set', 'span']))
    expect(standard.questionTypes).not.toContain('span')
    expect(standard.modalities).not.toContain('video')
    expect(standard.lacks.join(' ')).toMatch(/presets, set or span/)
    expect(remoteProtocol('vllm-sr/4.0')).toBe(native)
    expect(remoteProtocol(undefined)).toBe(standard)
  })

  it('sends a typed key once, a gateway’s header and prefix, or nothing', () => {
    const form = {
      ...emptyRemoteForm(),
      endpoint: ' https://api.example.com/v1/systemone ',
      key: ' sk-1 ',
    }
    expect(remoteConnectionBody(form)).toEqual({
      endpoint: 'https://api.example.com/v1/systemone',
      schema: 'vllm-sr/5.0',
      timeout_ms: 3000,
      auth: { mode: 'key', key: 'sk-1' },
    })
    expect(
      remoteConnectionBody({ ...form, authMode: 'header', header: 'X-Gateway-Key', prefix: '' })
        .auth,
    ).toEqual({ mode: 'key', key: 'sk-1', header: 'X-Gateway-Key', prefix: '' })
    expect(remoteConnectionBody({ ...form, authMode: 'none' }).auth).toEqual({ mode: 'none' })
    expect(
      remoteConnectionBody({ ...form, protocol: 'systemone/0.2', stateText: true }).deviations,
    ).toEqual(['state_text'])
    expect(remoteConnectionBody({ ...form, stateText: true }).deviations).toBeUndefined()
  })

  it('checks the fields before calling the API', () => {
    expect(remoteFormErrors(emptyRemoteForm())).toEqual({
      endpoint: 'Enter the URL the Router sends questions to.',
      key: 'Enter the API key, or choose no authentication.',
    })
    expect(
      remoteFormErrors({ ...emptyRemoteForm(), endpoint: 'api.example.com', authMode: 'none' })
        .endpoint,
    ).toMatch(/http:\/\/ or https:\/\//)
  })

  it('names a deployment from its model, around the names taken', () => {
    expect(remoteDeploymentName('vllm-sr/vela3-mini', new Set())).toBe('remote-vela3-mini')
    expect(remoteDeploymentName('acme/Decider 1', new Set(['remote-decider-1']))).toBe(
      'remote-decider-1-2',
    )
  })

  it('maps errors to the field they are about, and never shows a stored key', () => {
    expect(remoteErrorField('credential_refused')).toBe('key')
    expect(remoteErrorField('restricted_endpoint')).toBe('endpoint')
    expect(remoteErrorField('rate_limited')).toBeNull()
    expect(
      remoteAuthLabel({
        auth: { api_key_file: '/state/provider-keys/key-1', header: 'X-Gateway-Key' },
      }),
    ).toBe('Key stored in this instance, sent in X-Gateway-Key')
    expect(remoteAuthLabel({ auth: { credential: 'delegated' } })).toBe(
      'Each user’s own credential',
    )
    expect(remoteAuthLabel({})).toBe('No key')
  })

  it('sums an answer up in a few words', () => {
    expect(
      remoteAnswerSummary({
        name: 'task',
        type: 'choice',
        question: 'q',
        choice: 'debug',
        confidence: 0.86,
      }),
    ).toBe('debug · 86%')
    expect(remoteAnswerSummary({ name: 'tools', type: 'noul', question: 'q', noul: 0.851 })).toBe(
      '85% yes',
    )
    expect(
      remoteAnswerSummary({ name: 'tools', type: 'noul', question: 'q', skipped: 'no noul' }),
    ).toBe('Not asked')
  })
})
