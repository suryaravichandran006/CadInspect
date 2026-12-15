// Run against the static live/ server with a locally generated replay.
const { chromium } = require('playwright')
const assert = require('node:assert/strict')
async function test() {
  const browser = await chromium.launch({ executablePath: process.env.CHROME })
  try {
    const page = await browser.newPage({ viewport: { width: 390, height: 844 } })
    const errors = []
    page.on('pageerror', (e) => errors.push(e.message))
    await page.goto('http://127.0.0.1:8787/')
    const dir = process.argv[2]
    await page.setInputFiles('#pack', dir + '/pack.json')
    await page.setInputFiles('#clip', dir + '/replay.webm')
    await page.click('#cloud')
    await page.click('#start')
    await page.waitForFunction(
      () => document.querySelector('#note').textContent === 'Recording complete',
      null,
      { timeout: 25000 },
    )
    assert.deepEqual(errors, [])
    assert.ok(await page.isVisible('canvas'))
    assert.ok(await page.isEnabled('#save'))
    const download = page.waitForEvent('download')
    await page.click('#log')
    const log = JSON.parse(require('node:fs').readFileSync(await (await download).path(), 'utf8'))
    assert.ok(log.some((r) => r.state === 'Registered' && r.objects.length))
    assert.ok(log.some((r) => r.state === 'Lost' && !r.pose))
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  } finally {
    await browser.close()
  }
}
test().catch((e) => {
  console.error(e)
  process.exitCode = 1
})
