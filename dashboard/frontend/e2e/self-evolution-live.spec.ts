import { mkdirSync } from 'node:fs'
import { expect, test, type Page } from '@playwright/test'

// Opt-in acceptance of the Self-Evolution page against a running Dashboard
// whose Router has routed and graded traffic for its active recipe.
// SELF_EVOLUTION_LIVE_URL is the Dashboard, whose admin
// SELF_EVOLUTION_ADMIN_EMAIL and SELF_EVOLUTION_ADMIN_PASSWORD sign in. The walk:
// the form, a run while it runs, its proposal with the evidence, and Accept,
// after which the configuration starts each changed decision on its new rung.
// Every shot is taken dark and light.
const dashboard = process.env.SELF_EVOLUTION_LIVE_URL ?? ''
const email = process.env.SELF_EVOLUTION_ADMIN_EMAIL ?? ''
const password = process.env.SELF_EVOLUTION_ADMIN_PASSWORD ?? ''
const shots = process.env.SELF_EVOLUTION_SHOTS ?? 'test-results/self-evolution-live/shots'

test.skip(
  !dashboard,
  'Set SELF_EVOLUTION_LIVE_URL to a running Dashboard with graded Router Replay.',
)

async function shot(
  page: Page,
  name: string,
  options: { settle?: number; fullPage?: boolean } = {},
) {
  for (const scheme of ['dark', 'light'] as const) {
    mkdirSync(`${shots}/${scheme}`, { recursive: true })
    await page.emulateMedia({ colorScheme: scheme })
    await page.waitForTimeout(options.settle ?? 450)
    await page.screenshot({
      path: `${shots}/${scheme}/${name}.png`,
      fullPage: options.fullPage,
      animations: 'disabled',
    })
  }
  await page.emulateMedia({ colorScheme: 'dark' })
}

interface ModelRef {
  model: string
  reasoning_effort?: string
}

async function startingModels(page: Page): Promise<Record<string, ModelRef[]>> {
  const response = await page.request.get(`${dashboard}/api/router/config/all`)
  const config = (await response.json()) as {
    recipes?: { decisions?: { name: string; modelRefs?: ModelRef[] }[] }[]
  }
  return Object.fromEntries(
    (config.recipes?.[0]?.decisions ?? []).map((decision) => [
      decision.name,
      decision.modelRefs ?? [],
    ]),
  )
}

test('runs Self-Evolution on the active recipe, shows its evidence, and applies an accepted proposal', async ({
  page,
}) => {
  test.setTimeout(10 * 60 * 1000)
  await page.emulateMedia({ colorScheme: 'dark' })
  const login = await page.request.post(`${dashboard}/api/auth/login`, {
    data: { email, password },
    headers: { Origin: dashboard },
  })
  expect(login.ok(), await login.text()).toBe(true)

  await page.goto(`${dashboard}/routing/self-evolution`)
  const form = page.getByTestId('rsi-form')
  await expect(form).toBeVisible({ timeout: 60000 })
  await expect(page.getByTestId('rsi-engine')).toHaveCount(0)
  await expect(form).toContainText('Software Engineering')
  await expect(page.getByText('Workdir')).toHaveCount(0)
  await form.getByRole('radio', { name: /Balanced/ }).click()
  await shot(page, '01-form')

  const before = await startingModels(page)
  await page.getByTestId('rsi-run').click()
  await expect(page.getByTestId('rsi-running')).toBeVisible()
  await shot(page, '02-running', { settle: 60 })

  const result = page.getByTestId('rsi-result')
  await expect(result).toContainText('Changes proposed', { timeout: 120000 })
  const changes = result.locator('[data-testid^="rsi-change-"]')
  expect(await changes.count()).toBeGreaterThan(0)
  await expect(result).toContainText('graded answers')
  await shot(page, '03-result', { fullPage: true })

  const changed = (await changes.evaluateAll((cards) =>
    cards.map((card) => card.getAttribute('data-testid')?.replace('rsi-change-', '') ?? ''),
  )) as string[]
  await page.getByTestId('rsi-accept').click()
  await expect(page.getByTestId('rsi-decided')).toContainText('Accepted', { timeout: 60000 })
  await shot(page, '04-accepted', { fullPage: true })

  const after = await startingModels(page)
  for (const name of changed) {
    expect(after[name], `${name} starts where it did`).not.toEqual(before[name])
  }
})
