import { expect, test } from '@playwright/test'

import { gotoSelfEvolution, mockSelfEvolution } from './support/selfEvolution'

test.describe('Self-Evolution', () => {
  test('explains a missing engine in one sentence and keeps internals out of the page', async ({
    page,
  }) => {
    await mockSelfEvolution(page, 'engine-missing')
    await gotoSelfEvolution(page)
    await expect(page.getByTestId('rsi-engine')).toContainText('Python package numpy')
    await expect(page.getByTestId('rsi-run')).toBeDisabled()
    for (const internal of ['Traceback', 'Workdir', 'PID', 'intent.yaml', 'ledger', 'state.json']) {
      await expect(page.getByText(internal)).toHaveCount(0)
    }
  })

  test('says in one sentence where graded answers come from when there are none', async ({
    page,
  }) => {
    await mockSelfEvolution(page, 'empty')
    await gotoSelfEvolution(page)
    await expect(page.getByTestId('rsi-summary-graded')).toContainText('0 of 40')
    await expect(page.getByTestId('rsi-empty')).toContainText('No graded answers yet')
    await expect(page.getByTestId('rsi-history-empty')).toBeVisible()
  })

  test('runs with the chosen goal, proposes changes as rows, and accepts one, then the rest', async ({
    page,
  }) => {
    const calls = await mockSelfEvolution(page, 'idle')
    await gotoSelfEvolution(page)
    await expect(page.getByTestId('rsi-summary-recipe')).toContainText('Software Engineering')
    await expect(page.getByTestId('rsi-summary-graded')).toContainText('36 of 40')
    await page.getByRole('radio', { name: 'Quality first' }).click()
    await page.getByTestId('rsi-run').click()
    await expect(page.getByTestId('rsi-running')).toContainText('Weighing the graded answers')
    expect(calls.run[0]).toEqual({ goal: 'quality_first', min_answers: 8 })

    const implement = page.getByTestId('rsi-change-implement')
    await expect(implement).toContainText('One rung up', { timeout: 10_000 })
    await expect(implement).toContainText('Graded')
    await expect(implement.getByTestId('rsi-ladder')).toHaveAttribute(
      'aria-label',
      'Ladder: starts on rung 2 of 3 now, rung 3 proposed',
    )
    await expect(implement).toContainText('8 underpowered')
    await expect(implement).toContainText('at least 57% at 95% confidence')
    const plan = page.getByTestId('rsi-change-plan')
    await expect(plan).toContainText('Graded and shadow-measured')
    await expect(plan).toContainText('Shadow, rung below')
    await expect(page.getByTestId('rsi-stays')).toContainText('Needs 5 more graded answers (3 of 8).')
    await expect(page.getByTestId('rsi-stays')).toContainText('Already on the lowest rung')

    await page.getByTestId('rsi-accept-implement').click()
    await expect(implement.getByTestId('rsi-decided')).toContainText('Accepted')
    expect(calls.accept[0]).toEqual({ id: 'rsi-run-2', decisions: ['implement'] })
    await expect(page.getByTestId('rsi-accept-all')).toHaveCount(0)
    await page.getByTestId('rsi-accept-plan').click()
    await expect(plan.getByTestId('rsi-decided')).toContainText('Accepted')
  })

  test('accepts every proposed change at once, or rejects one and leaves it as it is', async ({
    page,
  }) => {
    const calls = await mockSelfEvolution(page, 'result')
    await gotoSelfEvolution(page)
    await page.getByTestId('rsi-reject-plan').click()
    await expect(page.getByTestId('rsi-change-plan').getByTestId('rsi-decided')).toContainText(
      'Rejected',
    )
    expect(calls.reject[0]).toEqual({ id: 'rsi-run-1', decisions: ['plan'] })
    await page.getByTestId('rsi-accept-implement').click()
    await expect(page.getByTestId('rsi-change-implement')).toContainText('Accepted')
    expect(calls.accept).toEqual([{ id: 'rsi-run-1', decisions: ['implement'] }])
  })

  test('shows the checks after Accept, a revert they propose, and the history as a timeline', async ({
    page,
  }) => {
    const calls = await mockSelfEvolution(page, 'history')
    await gotoSelfEvolution(page)
    await expect(page.getByTestId('rsi-summary-checks')).toContainText('1 holding, 1 worse')
    const revert = page.getByTestId('rsi-change-revert:plan')
    await expect(revert).toContainText('Revert')
    await expect(revert).toContainText('Check after Accept')
    await expect(revert).toContainText('7 of 8 fell short after the move')
    await expect(page.getByTestId('rsi-change-implement')).toContainText('Accepted')
    const history = page.getByTestId('rsi-history')
    await expect(history).toContainText('Check: plan revert proposed')
    await expect(history).toContainText('Check: implement holding')
    await expect(history).toContainText('Shadow answers on')
    await page.getByTestId('rsi-accept-revert:plan').click()
    expect(calls.accept[0]).toEqual({ id: 'rsi-run-1', decisions: ['revert:plan'] })
  })

  test('turns shadow answers on only through a confirmed change with a rate and a daily cap', async ({
    page,
  }) => {
    const calls = await mockSelfEvolution(page, 'idle')
    await gotoSelfEvolution(page)
    const shadow = page.getByTestId('rsi-shadow')
    await expect(shadow).toContainText('Off')
    await shadow.getByLabel('Sample rate').fill('20')
    await shadow.getByLabel('Daily cap').fill('5')
    await page.getByTestId('rsi-shadow-switch').click()
    const confirm = page.getByTestId('rsi-shadow-confirm')
    await expect(confirm).toContainText('3 decisions get a shadow on the rung below its start')
    await expect(confirm).toContainText('$5.00 a day')
    expect(calls.shadow).toHaveLength(0)
    await page.getByTestId('rsi-shadow-apply').click()
    await expect(shadow).toContainText('On')
    await expect(page.getByTestId('rsi-shadow-spend')).toContainText('of $5.00')
    expect(calls.shadow[0]).toEqual({ enabled: true, sample_rate: 0.2, daily_cap: 5 })
  })
})
