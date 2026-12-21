import { defineConfig, devices } from '@playwright/test'

// Opt-in acceptance against an already-running Dashboard and Router. No
// development server or retries.
export default defineConfig({
  testDir: './e2e',
  testMatch: 'decision-remote-live.spec.ts',
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 600000,
  expect: { timeout: 30000 },
  outputDir: process.env.DASHBOARD_LIVE_OUTPUT ?? 'test-results/decision-remote-live',
  reporter: [['line']],
  use: {
    ...devices['Desktop Chrome'],
    viewport: { width: 1440, height: 900 },
    colorScheme: 'dark',
    actionTimeout: 60000,
    trace: 'off',
    screenshot: 'off',
  },
  projects: [{ name: 'chromium' }],
})
