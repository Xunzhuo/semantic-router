import { expect, test, type Page, type Route } from '@playwright/test'
import { mockAuthenticatedAppShell } from './support/auth'

const KEY = 'sk-fixture-remote-key'
const NATIVE = 'https://systemone.example.com/v1/systemone'
const STANDARD = 'https://api.example.com/v1/systemone'

const reply = (route: Route, data: unknown, status = 200) =>
  route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(data) })

const nativeModels = {
  listed: true,
  latency_ms: 38,
  models: [
    {
      id: 'vllm-sr/vela3-mini',
      description: 'Vela 3 Mini',
      card: true,
      question_types: ['choice', 'noul', 'score', 'set', 'span'],
      modalities: ['text', 'image', 'video'],
      max_input_tokens: 32768,
    },
  ],
}

const answered = (schema: string, model: string) => ({
  model,
  schema,
  state:
    'The checkout service returns HTTP 500 since this morning’s deploy. Find the cause and fix it.',
  latency_ms: 412,
  passed: true,
  answers: [
    {
      name: 'task',
      type: 'choice',
      question: 'What kind of work does this request ask for?',
      choice: 'debug',
      confidence: 0.86,
      probabilities: { debug: 0.86, build: 0.07, explain: 0.07 },
    },
    {
      name: 'needs_tools',
      type: 'noul',
      question: 'Does answering it need to run code or read files?',
      noul: 0.85,
    },
  ],
})

async function mockDecisionPage(page: Page) {
  await mockAuthenticatedAppShell(page, { settings: { platform: 'cpu' } })
  const global = {
    model_catalog: {
      system: { decision_model: { deployment: 'primary' } },
      deployments: {
        primary: { provider: 'model_runtime', artifact: 'vllm-sr/vela3-fast', device: 'cpu' },
      } as Record<string, Record<string, unknown>>,
    },
  }
  const config = {
    version: 'v0.5',
    global,
    providers: { models: [] },
    recipes: [
      {
        name: 'default',
        signals: {
          systemone: [
            { name: 'task-kind', question: { type: 'choice' } },
            { name: 'pii-spans', question: { type: 'span' } },
          ],
        },
        decisions: [],
      },
    ],
  }
  const calls = {
    models: [] as Record<string, unknown>[],
    test: [] as Record<string, unknown>[],
    save: [] as Record<string, unknown>[],
    update: [] as Record<string, unknown>[],
  }
  await page.route('**/api/router/config/all', (route) => reply(route, config))
  await page.route('**/api/router/config/global', (route) => reply(route, global))
  await page.route('**/api/router/api/v1/config/hash', (route) =>
    reply(route, {
      generated_runtime_hash: 'a',
      active_runtime_hash: 'a',
      activation_status: 'active',
    }),
  )
  await page.route('**/api/router/api/v1/inventory/model-runtime', (route) =>
    reply(route, { deployments: [] }),
  )
  await page.route('**/api/instance', (route) =>
    reply(route, {
      ownership: 'managed',
      controller_available: false,
      observed_mode: 'router',
      active_deployment: 'primary',
    }),
  )
  await page.route('**/api/decision-model/tasks', (route) =>
    reply(route, { default_deployment: 'primary', tasks: [], deployments: [], bindings: [] }),
  )
  await page.route('**/api/decision-model/remote/models', async (route) => {
    const body = route.request().postDataJSON() as Record<string, unknown>
    calls.models.push(body)
    if (body.endpoint === STANDARD)
      return reply(route, {
        listed: true,
        latency_ms: 51,
        models: [{ id: 'acme/decider-1', description: 'A hosted decision model.', card: false }],
      })
    if ((body.auth as { key?: string }).key !== KEY)
      return reply(
        route,
        {
          error: 'credential_refused',
          message: 'systemone.example.com refused the key (HTTP 401). Check the key.',
        },
        502,
      )
    return reply(route, nativeModels)
  })
  await page.route('**/api/decision-model/remote/test', async (route) => {
    const body = route.request().postDataJSON() as { schema: string; model: string }
    calls.test.push(body)
    return reply(route, answered(body.schema, body.model))
  })
  await page.route('**/api/decision-model/remote', async (route) => {
    const body = route.request().postDataJSON() as Record<string, unknown>
    calls.save.push(body)
    global.model_catalog.deployments[String(body.name)] = {
      provider: 'systemone',
      endpoint: body.endpoint,
      model: body.model,
      schema: body.schema,
      auth: { api_key_file: '/state/provider-keys/key-1' },
    }
    return reply(route, { status: 'success' })
  })
  await page.route('**/api/router/config/update', async (route) => {
    const body = route.request().postDataJSON() as { global: typeof global }
    calls.update.push(body)
    global.model_catalog = body.global.model_catalog
    return reply(route, { status: 'success' })
  })
  return calls
}

async function openConnect(page: Page) {
  await page.goto('/models/decision')
  await expect(page.getByRole('heading', { name: 'Catalog', exact: true })).toBeVisible({
    timeout: 30_000,
  })
  await page.getByTestId('remote-connect-open').click()
  const dialog = page.getByTestId('remote-connect')
  await expect(dialog).toBeVisible()
  return dialog
}

test.describe('Connect a System One API', () => {
  test('connects a native API, tests it, and makes it the default without the key reaching the configuration', async ({
    page,
  }) => {
    const calls = await mockDecisionPage(page)
    const dialog = await openConnect(page)
    await dialog.getByTestId('remote-connect-next').click()
    await expect(dialog).toContainText('Enter the URL the Router sends questions to.')
    await expect(dialog).toContainText('Enter the API key, or choose no authentication.')
    expect(calls.models).toHaveLength(0)

    await dialog.locator('#remote-endpoint').fill(NATIVE)
    await dialog.locator('#remote-key').fill(KEY)
    await expect(dialog.locator('#remote-key')).toHaveAttribute('type', 'password')
    await dialog.getByTestId('remote-connect-next').click()
    expect(calls.models[0]).toEqual({
      endpoint: NATIVE,
      schema: 'vllm-sr/5.0',
      timeout_ms: 3000,
      auth: { mode: 'key', key: KEY },
    })
    await expect(dialog.getByTestId('remote-model-vllm-sr/vela3-mini')).toContainText(
      'Card from the API',
    )
    await expect(dialog.getByTestId('remote-model-next')).toBeDisabled()
    await dialog.getByTestId('remote-run-test').click()
    await expect(dialog.getByTestId('remote-test-result')).toContainText('412 ms')
    await expect(dialog.getByTestId('remote-answer-task')).toContainText('86%')
    expect(calls.test[0]).toMatchObject({
      model: 'vllm-sr/vela3-mini',
      question_types: ['choice', 'noul', 'score', 'set', 'span'],
    })

    await dialog.getByTestId('remote-model-next').click()
    await expect(dialog.locator('#remote-name')).toHaveValue('remote-vela3-mini')
    await dialog.getByRole('radio', { name: /Default decision model/ }).click()
    await dialog.getByTestId('remote-save').click()
    await expect(dialog).toBeHidden()
    expect(calls.save[0]).toMatchObject({
      name: 'remote-vela3-mini',
      model: 'vllm-sr/vela3-mini',
      auth: { key: KEY },
    })
    expect(calls.save[0]).not.toHaveProperty('capabilities')
    expect(calls.update).toHaveLength(1)
    expect(JSON.stringify(calls.update[0])).not.toContain(KEY)
    expect(calls.update[0]).toMatchObject({
      global: {
        model_catalog: { system: { decision_model: { deployment: 'remote-vela3-mini' } } },
      },
    })
  })

  test('declares what a standard API’s model answers, with no set or span questions, and saves it unbound', async ({
    page,
  }) => {
    const calls = await mockDecisionPage(page)
    const dialog = await openConnect(page)
    await dialog.locator('#remote-endpoint').fill(STANDARD)
    await dialog.getByTestId('remote-protocol-systemone/0.2').click()
    await dialog.getByRole('checkbox', { name: 'The API takes only text states' }).click()
    await dialog.getByRole('radio', { name: 'None' }).click()
    await dialog.getByTestId('remote-connect-next').click()
    expect(calls.models[0]).toMatchObject({
      schema: 'systemone/0.2',
      deviations: ['state_text'],
      auth: { mode: 'none' },
    })
    await expect(dialog.getByTestId('remote-model-acme/decider-1')).toContainText('No card')
    await expect(dialog.getByRole('checkbox', { name: 'Span questions' })).toHaveCount(0)
    await expect(dialog.getByRole('checkbox', { name: 'Reads video' })).toHaveCount(0)
    await dialog.getByRole('checkbox', { name: 'Score questions' }).click()
    await dialog.getByTestId('remote-run-test').click()
    await expect(dialog.getByTestId('remote-test-result')).toContainText('systemone/0.2')
    expect(calls.test[0]).toMatchObject({ question_types: ['choice', 'noul'] })
    await dialog.getByTestId('remote-model-next').click()
    await dialog.getByRole('radio', { name: /Not yet/ }).click()
    await dialog.getByTestId('remote-save').click()
    await expect(dialog).toBeHidden()
    expect(calls.save[0]).toMatchObject({
      name: 'remote-decider-1',
      deviations: ['state_text'],
      capabilities: { question_types: ['choice', 'noul'], modalities: ['text'] },
    })
    expect(calls.update).toHaveLength(0)
  })

  test('marks the key’s field when the API refuses it', async ({ page }) => {
    await mockDecisionPage(page)
    const dialog = await openConnect(page)
    await dialog.locator('#remote-endpoint').fill(NATIVE)
    await dialog.locator('#remote-key').fill('sk-wrong')
    await dialog.getByTestId('remote-connect-next').click()
    await expect(dialog.getByText('refused the key (HTTP 401)')).toBeVisible()
    await expect(dialog.getByRole('alert')).toHaveCount(0)
    await expect(dialog.locator('#remote-key')).toHaveAttribute('aria-invalid', 'true')
  })
})
