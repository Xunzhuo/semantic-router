import { mkdirSync } from 'node:fs'
import { expect, test, type Page } from '@playwright/test'

// Opt-in acceptance of "Connect a System One API" on the decision models page,
// against a running Dashboard and a mock System One server that speaks
// vllm-sr/5.0 at /native, systemone/0.2 at /standard, and vllm-sr/5.0 behind a
// gateway that reads its key from X-Gateway-Key at /gateway (the provider
// mocker's systemone_remote). DECISION_REMOTE_LIVE_URL is the Dashboard, whose
// admin DECISION_REMOTE_ADMIN_EMAIL and DECISION_REMOTE_ADMIN_PASSWORD sign in;
// DECISION_REMOTE_SYSTEMONE_URL is the mock and DECISION_REMOTE_SYSTEMONE_KEY
// its key. Every shot is taken dark and light.
const dashboard = process.env.DECISION_REMOTE_LIVE_URL ?? ''
const systemOne = (process.env.DECISION_REMOTE_SYSTEMONE_URL ?? '').replace(/\/$/, '')
const key = process.env.DECISION_REMOTE_SYSTEMONE_KEY ?? ''
const email = process.env.DECISION_REMOTE_ADMIN_EMAIL ?? ''
const password = process.env.DECISION_REMOTE_ADMIN_PASSWORD ?? ''
const binding = process.env.DECISION_REMOTE_BINDING ?? 'default'
const shots = process.env.DECISION_REMOTE_SHOTS ?? 'test-results/decision-remote-live/shots'

test.skip(
  !dashboard || !systemOne,
  'Set DECISION_REMOTE_LIVE_URL and DECISION_REMOTE_SYSTEMONE_URL to a running Dashboard and System One mock.',
)

async function shot(page: Page, name: string, settle = 450) {
  for (const scheme of ['dark', 'light'] as const) {
    mkdirSync(`${shots}/${scheme}`, { recursive: true })
    await page.emulateMedia({ colorScheme: scheme })
    await page.waitForTimeout(settle)
    await page.screenshot({ path: `${shots}/${scheme}/${name}.png`, animations: 'disabled' })
  }
  await page.emulateMedia({ colorScheme: 'dark' })
}

async function signIn(page: Page) {
  const response = await page.request.post(`${dashboard}/api/auth/login`, {
    data: { email, password },
    headers: { Origin: dashboard },
  })
  expect(response.ok(), await response.text()).toBe(true)
}

async function openConnect(page: Page) {
  await page.goto(`${dashboard}/models/decision`)
  await expect(page.getByRole('heading', { name: 'Catalog', exact: true })).toBeVisible({
    timeout: 60000,
  })
  await page.getByTestId('remote-connect-open').click()
  const dialog = page.getByTestId('remote-connect')
  await expect(dialog).toBeVisible()
  return dialog
}

test('connects a remote System One API in each protocol, tests it, and binds it', async ({
  page,
}) => {
  test.setTimeout(10 * 60 * 1000)
  await page.emulateMedia({ colorScheme: 'dark' })
  await signIn(page)

  // vLLM-SR native, with a key: the listing's cards, a test, then the default.
  let dialog = await openConnect(page)
  await dialog.locator('#remote-endpoint').fill(`${systemOne}/native/v1/systemone`)
  await dialog.getByTestId('remote-protocol-vllm-sr/5.0').click()
  await dialog.locator('#remote-key').fill(key)
  await shot(page, '01-connect-form')
  await dialog.getByTestId('remote-connect-next').click()
  await expect(dialog.getByTestId('remote-model-vllm-sr/vela3-mini')).toContainText(
    'Card from the API',
  )
  await expect(dialog.getByTestId('remote-model-vllm-sr/d3-flash')).toBeVisible()
  await dialog.getByTestId('remote-run-test').click()
  const result = dialog.getByTestId('remote-test-result')
  await expect(result).toContainText('Answered')
  await expect(dialog.getByTestId('remote-answer-task')).toContainText('debug')
  await expect(dialog.getByTestId('remote-answer-needs_tools')).toContainText('yes')
  await shot(page, '02-test-result')
  await dialog.getByTestId('remote-model-next').click()
  await expect(dialog.locator('#remote-name')).toHaveValue('remote-vela3-mini')
  await dialog
    .getByRole('radio', { name: binding === 'default' ? /Default decision model/ : /Not yet/ })
    .click()
  await shot(page, '03-use-it')
  await dialog.getByTestId('remote-save').click()
  await expect(dialog).toBeHidden({ timeout: 60000 })
  if (binding === 'default') {
    const defaultCard = page.getByRole('region', { name: 'Default decision model' })
    await expect(defaultCard).toContainText('remote-vela3-mini', { timeout: 60000 })
    await defaultCard.scrollIntoViewIfNeeded()
  }
  await expect(page.getByText('remote-vela3-mini').first()).toBeVisible()
  await shot(page, '04-bound')

  // Its sheet tests it again with the key the instance stored.
  await page.goto(`${dashboard}/models/decision?deployment=remote-vela3-mini`)
  const details = page.getByTestId('remote-connection-details')
  await expect(details).toContainText('Key stored in this instance')
  await details.getByTestId('remote-test-now').click()
  await expect(details.getByTestId('remote-test-result')).toContainText('Answered')
  await shot(page, '05-sheet-stored-key')

  // The System One standard: no cards, so the capabilities are declared.
  dialog = await openConnect(page)
  await dialog.locator('#remote-endpoint').fill(`${systemOne}/standard/v1/systemone`)
  await dialog.getByTestId('remote-protocol-systemone/0.2').click()
  await expect(dialog).toContainText('The API takes only text states')
  await dialog.locator('#remote-key').fill(key)
  await dialog.getByTestId('remote-connect-next').click()
  await expect(dialog.getByTestId('remote-model-acme/decider-1')).toContainText('No card')
  await expect(dialog).toContainText('What it answers')
  await expect(dialog.getByRole('checkbox', { name: 'Span questions' })).toHaveCount(0)
  await dialog.getByTestId('remote-run-test').click()
  await expect(dialog.getByTestId('remote-test-result')).toContainText('systemone/0.2')
  await shot(page, '06-standard-declared')
  await dialog.getByTestId('remote-model-next').click()
  await dialog.getByRole('radio', { name: /Not yet/ }).click()
  await dialog.getByTestId('remote-save').click()
  await expect(dialog).toBeHidden({ timeout: 60000 })
  await expect(page.getByText('remote-decider-1').first()).toBeVisible()

  // A gateway that reads its key from its own header refuses the Bearer header,
  // and says so on the key's field.
  dialog = await openConnect(page)
  await dialog.locator('#remote-endpoint').fill(`${systemOne}/gateway/v1/systemone`)
  await dialog.locator('#remote-key').fill(key)
  await dialog.getByTestId('remote-connect-next').click()
  await expect(dialog).toContainText('refused the key (HTTP 401)')
  await dialog.getByRole('radio', { name: 'Gateway header' }).click()
  await dialog.locator('#remote-header').fill('X-Gateway-Key')
  await dialog.locator('#remote-key').fill(key)
  await dialog.getByTestId('remote-connect-next').click()
  await expect(dialog.getByTestId('remote-model-vllm-sr/vela3-mini')).toBeVisible()
  await shot(page, '07-gateway-header')
})
