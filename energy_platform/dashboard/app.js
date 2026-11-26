'use strict';

// Tiles and the live chart change every few seconds; the rest only once per bucket.
const FAST_MS = 5000;
const SLOW_MS = 60000;

const KIND = { spike: 'جهش', sustained: 'مصرف پیوسته' };

const $ = (id) => document.getElementById(id);

const state = {
  info: null,
  circuitId: null,
  seriesChart: null,
  liveChart: null,
  now: null,
};

let fmt = makeFormatters('Asia/Tehran');

// Formatting: Persian digits, Jalali dates, the household's time zone.

function makeFormatters(timeZone) {
  const clock = new Intl.DateTimeFormat('fa-IR', { timeZone, hour: '2-digit', minute: '2-digit', hourCycle: 'h23' });
  const day = new Intl.DateTimeFormat('fa-IR', { timeZone, day: 'numeric', month: 'long' });
  const dayTime = new Intl.DateTimeFormat('fa-IR', {
    timeZone, weekday: 'short', day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit', hourCycle: 'h23',
  });
  const plainClock = new Intl.DateTimeFormat('en-GB', { timeZone, hour: '2-digit', minute: '2-digit', hourCycle: 'h23' });
  return {
    timeZone,
    clock: (date) => clock.format(date),
    day: (date) => day.format(date),
    dayTime: (date) => dayTime.format(date),
    isMidnight: (date) => plainClock.format(date) === '00:00',
  };
}

function num(value, digits = 0) {
  if (value == null || Number.isNaN(value)) return '–';
  return value.toLocaleString('fa-IR', { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function ago(seconds) {
  if (seconds == null) return '–';
  if (seconds < 60) return `${num(Math.max(0, Math.round(seconds)))} ثانیه پیش`;
  if (seconds < 3600) return `${num(Math.round(seconds / 60))} دقیقه پیش`;
  if (seconds < 86400) return `${num(Math.round(seconds / 3600))} ساعت پیش`;
  return `${num(Math.round(seconds / 86400))} روز پیش`;
}

function duration(ms) {
  const minutes = Math.round(ms / 60000);
  if (minutes < 60) return `${num(minutes)} دقیقه`;
  const hours = Math.floor(minutes / 60);
  const rest = minutes % 60;
  return rest ? `${num(hours)} ساعت و ${num(rest)} دقیقه` : `${num(hours)} ساعت`;
}

function energy(kwh) {
  return kwh < 1 ? `${num(kwh * 1000)} وات‌ساعت` : `${num(kwh, 2)} کیلووات‌ساعت`;
}

// Server

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...options });
  if (!response.ok) {
    throw new Error(`${options.method || 'GET'} ${path} -> ${response.status}`);
  }
  return response.json();
}

function setConnection(level, text) {
  const el = $('connection');
  el.className = `connection ${level}`;
  el.textContent = text;
}

// Charts

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function axis(values, extra = {}) {
  return {
    stroke: cssVar('--muted'),
    grid: { stroke: cssVar('--grid'), width: 1 },
    ticks: { stroke: cssVar('--grid'), width: 1 },
    font: `12px ${cssVar('--font')}`,
    values,
    ...extra,
  };
}

const timeAxis = () => axis((u, splits) => splits.map((s) => {
  const date = new Date(s * 1000);
  return fmt.isMidnight(date) ? fmt.day(date) : fmt.clock(date);
}));

const ampAxis = () => axis((u, splits) => splits.map((v) => num(v, Number.isInteger(v) ? 0 : 1)), {
  size: 46,
  label: 'آمپر',
  labelSize: 22,
  labelFont: `12px ${cssVar('--font')}`,
});

const amps = (u, v) => (v == null ? '–' : `${num(v, 2)} A`);

function nowLine() {
  return {
    hooks: {
      draw: [(u) => {
        if (state.now == null) return;
        const x = Math.round(u.valToPos(state.now, 'x', true));
        const { left, top, width, height } = u.bbox;
        if (x < left || x > left + width) return;
        const ratio = window.devicePixelRatio || 1;
        const ctx = u.ctx;
        ctx.save();
        ctx.strokeStyle = cssVar('--muted');
        ctx.lineWidth = ratio;
        ctx.setLineDash([4 * ratio, 4 * ratio]);
        ctx.beginPath();
        ctx.moveTo(x, top);
        ctx.lineTo(x, top + height);
        ctx.stroke();
        ctx.restore();
      }],
    },
  };
}

function createSeriesChart() {
  const el = $('series-chart');
  const anomaly = cssVar('--anomaly');
  return new uPlot({
    width: el.clientWidth,
    height: 320,
    tzDate: (ts) => uPlot.tzDate(new Date(ts * 1000), fmt.timeZone),
    scales: { x: { time: true }, y: { range: (u, min, max) => [0, Math.max(1, max * 1.08)] } },
    series: [
      { label: 'زمان', value: (u, ts) => (ts == null ? '–' : fmt.dayTime(new Date(ts * 1000))) },
      { label: 'مصرف', stroke: cssVar('--actual'), width: 2, value: amps },
      { label: 'پیش‌بینی', stroke: cssVar('--forecast'), width: 1.5, dash: [6, 4], value: amps },
      { label: 'حد بالای عادی', stroke: cssVar('--band-edge'), width: 1, value: amps },
      { label: 'حد پایین عادی', stroke: cssVar('--band-edge'), width: 1, value: amps },
      {
        label: 'ناهنجاری',
        stroke: anomaly,
        width: 0,
        paths: () => null,
        points: { show: true, size: 9, stroke: anomaly, fill: anomaly },
        value: amps,
      },
    ],
    bands: [{ series: [3, 4], fill: cssVar('--band') }],
    axes: [timeAxis(), ampAxis()],
    plugins: [nowLine()],
  }, [[], [], [], [], [], []], el);
}

function createLiveChart() {
  const el = $('live-chart');
  return new uPlot({
    width: el.clientWidth,
    height: 220,
    tzDate: (ts) => uPlot.tzDate(new Date(ts * 1000), fmt.timeZone),
    scales: {
      // Always the last ten minutes, so the axis doesn't jump while data trickles in.
      x: { time: true, range: () => [Date.now() / 1000 - 600, Date.now() / 1000] },
      y: { range: (u, min, max) => [0, Math.max(1, max * 1.1)] },
    },
    series: [
      { label: 'زمان', value: (u, ts) => (ts == null ? '–' : fmt.clock(new Date(ts * 1000))) },
      { label: 'جریان', stroke: cssVar('--actual'), width: 1.5, value: amps, points: { show: false } },
    ],
    axes: [axis((u, splits) => splits.map((s) => fmt.clock(new Date(s * 1000)))), ampAxis()],
  }, [[], []], el);
}

function resizeCharts() {
  for (const [chart, id] of [[state.seriesChart, 'series-chart'], [state.liveChart, 'live-chart']]) {
    if (chart) chart.setSize({ width: $(id).clientWidth, height: chart.height });
  }
}

// Rendering

function renderSummary(s) {
  const latest = s.latest;
  $('current').textContent = latest ? num(latest.current_a, 2) : '–';
  $('power').textContent = latest ? num(latest.power_w) : '–';
  $('power-note').textContent = `وات، با فرض ولتاژ ${num(s.circuit.nominal_voltage)} ولت`;
  $('energy').textContent = num(s.energy_today_kwh, 2);
  $('forecast-label').textContent = `پیش‌بینی ${num(s.forecast_hours)} ساعت آینده`;
  $('forecast').textContent = num(s.forecast_kwh, 2);
  $('forecast-note').textContent = s.forecast_kwh == null ? 'مدل هنوز آماده نیست' : 'کیلووات‌ساعت';

  if (!latest) {
    setConnection('stale', 'هنوز داده‌ای نرسیده');
  } else {
    const level = latest.age_s < 60 ? 'ok' : latest.age_s < 600 ? 'stale' : 'down';
    setConnection(level, `آخرین داده: ${ago(latest.age_s)}`);
  }

  const status = $('status');
  const note = $('status-note');
  const banner = $('alert');
  const anomaly = s.active_anomaly;
  banner.hidden = !anomaly;
  if (anomaly) {
    status.textContent = 'ناهنجاری';
    status.className = 'value anomaly';
    note.textContent = `${KIND[anomaly.kind]} از ساعت ${fmt.clock(new Date(anomaly.start))}`;
    banner.textContent = describeAnomaly(anomaly);
  } else if (!s.model) {
    status.textContent = 'در حال یادگیری';
    status.className = 'value learning';
    note.textContent = `${num(s.history_days, 1)} از ${num(state.info.min_training_days)} روز داده‌ی لازم جمع شده`;
  } else {
    status.textContent = 'عادی';
    status.className = 'value normal';
    note.textContent = 'مصرف در محدوده‌ی عادی';
  }
}

function describeAnomaly(a) {
  const since = fmt.clock(new Date(a.start));
  const size = `${num(a.peak_z, 1)} برابر انحراف معمول`;
  if (a.kind === 'sustained') {
    return `از ساعت ${since} مصرف این مدار پیوسته بیشتر از حد انتظار است (تا ${size}). ممکن است وسیله‌ای روشن مانده باشد.`;
  }
  return `ساعت ${since} مصرف به‌طور ناگهانی بالا رفت (${size} بالاتر از پیش‌بینی).`;
}

function renderSeries(s) {
  state.now = s.now;
  const flagged = s.t.map((_, i) => (s.flagged[i] ? s.actual[i] : null));
  state.seriesChart.setData([s.t, s.actual, s.expected, s.upper, s.lower, flagged]);
  const hasForecast = s.expected.some((v) => v != null);
  $('series-note').textContent = hasForecast
    ? `میانگین جریان در بازه‌های ${num(s.bucket_minutes)} دقیقه‌ای. نوار خاکستری محدوده‌ی عادی است `
      + `(پیش‌بینی به‌علاوه و منهای ${num(s.band_z, 1)} برابر انحراف معمول همان ساعت) و خط‌چین عمودی، زمان حال.`
    : `میانگین جریان در بازه‌های ${num(s.bucket_minutes)} دقیقه‌ای. `
      + 'پیش‌بینی وقتی نمایش داده می‌شود که داده‌ی کافی برای آموزش مدل جمع شده باشد.';
}

function renderAnomalies(list) {
  const body = $('anomalies');
  body.replaceChildren();
  if (!list.length) {
    const cell = body.insertRow().insertCell();
    cell.colSpan = 5;
    cell.textContent = 'در هفت روز گذشته ناهنجاری‌ای دیده نشده است.';
    return;
  }
  for (const a of list) {
    const start = new Date(a.start);
    const row = body.insertRow();
    row.insertCell().textContent = fmt.dayTime(start);
    row.insertCell().textContent = KIND[a.kind];
    const length = row.insertCell();
    length.textContent = a.ongoing ? 'ادامه دارد' : duration(new Date(a.end) - start);
    if (a.ongoing) length.className = 'ongoing';
    row.insertCell().textContent = `${num(a.peak_z, 1)}×`;
    row.insertCell().textContent = energy(a.excess_kwh);
  }
}

function renderHealth(health, circuitId) {
  const list = $('health');
  list.replaceChildren();
  const circuit = health.circuits.find((c) => c.id === circuitId);
  if (!circuit) return;

  const add = (term, text, bad) => {
    const dt = document.createElement('dt');
    const dd = document.createElement('dd');
    dt.textContent = term;
    dd.textContent = text;
    if (bad) dd.className = 'bad';
    list.append(dt, dd);
  };
  const job = (run) => {
    if (!run) return 'هنوز اجرا نشده';
    const age = ago((Date.now() - new Date(run.finished_at)) / 1000);
    return run.ok ? age : `${age}، با خطا: ${run.detail}`;
  };

  const age = circuit.last_reading_age_s;
  add('آخرین داده‌ی حسگر', ago(age), age == null || age > 120);
  const { received, expected } = circuit.samples_24h;
  const lost = expected - received;
  add('نمونه‌های ۲۴ ساعت گذشته',
    expected ? `${num(received)} از ${num(expected)}، ${num((lost / expected) * 100, 2)}٪ گم‌شده` : '–',
    lost > 0);
  add('آخرین اجرای تشخیص', job(circuit.jobs.detect), circuit.jobs.detect && !circuit.jobs.detect.ok);
  add('آخرین آموزش مدل', job(circuit.jobs.forecast), circuit.jobs.forecast && !circuit.jobs.forecast.ok);
}

function renderEvents(events) {
  const list = $('events');
  list.replaceChildren();
  for (const event of events.slice(0, 8)) {
    const item = document.createElement('li');
    const when = document.createElement('span');
    const start = new Date(event.started_at);
    when.textContent = event.ended_at
      ? `${fmt.dayTime(start)} تا ${fmt.clock(new Date(event.ended_at))}`
      : `از ${fmt.dayTime(start)}`;
    const note = document.createElement('span');
    note.className = 'note';
    note.textContent = event.note;
    item.append(when, note);
    if (!event.ended_at) {
      const stop = document.createElement('button');
      stop.className = 'secondary';
      stop.textContent = 'پایان';
      stop.addEventListener('click', () => stopEvent(event.id, stop));
      item.append(stop);
    }
    list.append(item);
  }
}

// Refresh loops

async function refreshFast() {
  const id = state.circuitId;
  if (id == null) return;
  try {
    const [summary, live] = await Promise.all([
      api(`/api/circuits/${id}/summary`),
      api(`/api/circuits/${id}/live?minutes=10`),
    ]);
    if (id !== state.circuitId) return;
    renderSummary(summary);
    state.liveChart.setData([live.t, live.current_a]);
  } catch (err) {
    console.error(err);
    setConnection('down', 'ارتباط با سرور قطع است');
  }
}

async function refreshSlow() {
  const id = state.circuitId;
  if (id == null) return;
  try {
    const [series, anomalies, health, events] = await Promise.all([
      api(`/api/circuits/${id}/series?hours=24&ahead=6`),
      api(`/api/circuits/${id}/anomalies?days=7`),
      api('/api/health'),
      api(`/api/circuits/${id}/controlled-events?days=30`),
    ]);
    if (id !== state.circuitId) return;
    renderSeries(series);
    renderAnomalies(anomalies);
    renderHealth(health, id);
    renderEvents(events);
  } catch (err) {
    console.error(err);
  }
}

async function refreshEvents() {
  renderEvents(await api(`/api/circuits/${state.circuitId}/controlled-events?days=30`));
}

async function stopEvent(eventId, button) {
  button.disabled = true;
  try {
    await api(`/api/controlled-events/${eventId}/stop`, { method: 'POST' });
    await refreshEvents();
  } catch (err) {
    console.error(err);
    button.disabled = false;
  }
}

$('event-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (state.circuitId == null) return;
  const button = event.target.querySelector('button');
  button.disabled = true;
  try {
    await api(`/api/circuits/${state.circuitId}/controlled-events`, {
      method: 'POST',
      body: JSON.stringify({ note: $('event-note').value.trim() }),
    });
    $('event-note').value = '';
    await refreshEvents();
  } catch (err) {
    console.error(err);
  } finally {
    button.disabled = false;
  }
});

$('circuit').addEventListener('change', (event) => {
  state.circuitId = Number(event.target.value);
  localStorage.setItem('circuit', event.target.value);
  refreshFast();
  refreshSlow();
});

// Start-up

async function loadCircuits() {
  let circuits;
  try {
    circuits = await api('/api/circuits');
  } catch (err) {
    setConnection('down', 'ارتباط با سرور قطع است');
    setTimeout(loadCircuits, FAST_MS);
    return;
  }
  $('empty').hidden = circuits.length > 0;
  if (!circuits.length) {
    setConnection('stale', 'منتظر اولین داده');
    setTimeout(loadCircuits, 10000);
    return;
  }

  const select = $('circuit');
  select.replaceChildren(...circuits.map((c) => new Option(c.name, c.id)));
  select.hidden = circuits.length < 2;
  const saved = Number(localStorage.getItem('circuit'));
  state.circuitId = circuits.some((c) => c.id === saved) ? saved : circuits[0].id;
  select.value = String(state.circuitId);
  refreshFast();
  refreshSlow();
}

async function start() {
  try {
    state.info = await api('/api/info');
  } catch (err) {
    setConnection('down', 'ارتباط با سرور برقرار نیست');
    setTimeout(start, FAST_MS);
    return;
  }
  fmt = makeFormatters(state.info.timezone);
  state.seriesChart = createSeriesChart();
  state.liveChart = createLiveChart();

  let resizeTimer;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(resizeCharts, 150);
  });
  // Axis labels are measured with the web font, which may arrive after the first draw.
  document.fonts?.ready.then(resizeCharts);

  await loadCircuits();
  setInterval(refreshFast, FAST_MS);
  setInterval(refreshSlow, SLOW_MS);
}

start();
