const byId = id => document.getElementById(id);
const labels = {PRESENT: 'Present', ABSENT: 'Absent', REVIEW_REQUIRED: 'Review required', NOT_VISIBLE: 'Not visible'};
const params = new URLSearchParams(location.search);
let samples = [];
let report;
let requestArgs;
let selected;
const option = (label, value) => new Option(label, value);
const sample = byId('sample');
const mode = byId('mode');
const testCase = byId('case');
const run = byId('run');

function item(tag, value, status) {
  const element = document.createElement(tag);
  element.textContent = value;
  if (status) element.dataset.status = status;
  return element;
}

function endpoint(route, args) {
  return '/api/' + route + '?' + new URLSearchParams({...requestArgs, ...args});
}

async function json(url) {
  const response = await fetch(url);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || 'Inspection request failed');
  return payload;
}

function loadSamples() {
  sample.replaceChildren(...samples.filter(s => s.case === testCase.value).map(s => option(s.name, s.key)));
  setMode();
}

function setMode() {
  mode.options[1].disabled = !samples.find(s => s.key === sample.value)?.reference;
  if (mode.options[1].disabled) mode.value = '0';
}

function showPanels() {
  if (!report) return;
  for (const view of ['cad', 'real']) {
    byId(view).src = endpoint('panel', {view, overlay: Number(byId('overlay').checked)});
  }
}

function showTable() {
  const search = byId('search').value.trim().toLowerCase();
  const filter = byId('filter').value;
  const rows = report.parts.filter(p => (!filter || p.status === filter) &&
    (!search || p.name.toLowerCase().includes(search) || String(p.id).padStart(2, '0').includes(search.replace(/^#/, ''))));
  byId('body').replaceChildren(...rows.map(p => {
    const line = item('tr', '');
    const cell = item('td', '');
    const button = item('button', '#' + String(p.id).padStart(2, '0'));
    button.addEventListener('click', () => selectPart(p));
    cell.append(button);
    line.setAttribute('aria-selected', String(p.id === selected));
    line.append(cell, item('td', p.display_name), item('td', labels[p.status], p.status));
    return line;
  }));
  if (!rows.length) {
    const line = item('tr', '');
    const cell = item('td', 'No matching components');
    cell.colSpan = 3;
    line.append(cell);
    byId('body').append(line);
  }
}

function selectPart(part) {
  selected = part.id;
  byId('part-status').replaceChildren(item('span', labels[part.status], part.status));
  byId('part-name').textContent = '#' + String(part.id).padStart(2, '0') + '  ' + part.name;
  byId('reason').textContent = part.reason;
  byId('crops').replaceChildren();
  for (const [view, caption, available] of [
    ['cad', 'CAD crop', part.cad_bbox],
    ['real', 'Photo crop', part.expected_bbox && report.registration.reliable]
  ]) {
    if (!available) continue;
    const figure = item('figure', '');
    const img = item('img', '');
    img.src = endpoint('crop', {view, id: part.id});
    img.alt = caption + ' of ' + part.display_name;
    figure.append(item('figcaption', caption), img);
    byId('crops').append(figure);
  }
  const locationLabel = v => v ? v.join(', ') + ' px' : 'Unavailable';
  const evidence = part.evidence;
  const details = [
    ['Expected center', locationLabel(report.registration.reliable ? part.expected_center : null)],
    ['Photo-supported center', locationLabel(part.observed_center)],
    ['Projected mask retained', Math.round(100*part.projected_visibility) + '%'],
    ['Registration', report.registration.reliable ? report.registration.method : 'Rejected'],
  ];
  if (evidence.edge_support !== undefined) details.push(['Edge support', evidence.edge_support.toFixed(2)]);
  if (evidence.chamfer_px !== undefined) details.push(['Contour-to-edge distance', evidence.chamfer_px.toFixed(1) + ' px']);
  if (evidence.contrast !== undefined) details.push(['Local contrast', evidence.contrast.toFixed(1)]);
  if (part.reference_change !== null) details.push(['Reference change', Math.round(100*part.reference_change) + '% of region']);
  byId('details').replaceChildren(...details.flatMap(([label,value]) => [item('dt', label), item('dd', value)]));
  showTable();
}

function showReport() {
  const reg = report.registration;
  byId('runtime').textContent = report.mode + ' · ' + Math.round(report.processing_ms) + ' ms\n' +
    (reg.reliable ? 'Registration verified · ' + reg.method : 'Registration rejected');
  byId('metrics').replaceChildren(...Object.entries({Total: report.total, ...report.counts}).map(([key, value]) => {
    const tile = item('div', '');
    tile.className = 'metric';
    const label = item('span', labels[key] || key, key);
    label.className = 'tag';
    tile.append(label, item('strong', value));
    return tile;
  }));
  const findings = report.parts.filter(p => ['ABSENT', 'REVIEW_REQUIRED'].includes(p.status));
  byId('findings').replaceChildren(...findings.map(p => {
    const button = item('button', '#' + String(p.id).padStart(2, '0') + '  ' + p.display_name + ' · ' + labels[p.status], p.status);
    button.className = 'finding';
    button.addEventListener('click', () => selectPart(p));
    return button;
  }));
  if (!findings.length) byId('findings').append(item('p', 'No absence or review findings among visible components.'));
  for (const format of ['csv', 'json']) byId(format).href = endpoint('export', {format});
  byId('legend').textContent = reg.reliable
    ? 'Dashed markers show expected locations for missing or uncertain parts. Small green markers show locations fitted to photo evidence.'
    : 'Registration was rejected. The photograph is shown without projected annotations.';
  selectPart(findings[0] || report.parts.find(p => p.status === 'PRESENT') || report.parts[0]);
  showPanels();
  byId('report').hidden = false;
}

async function inspect(event) {
  event?.preventDefault();
  if (run.disabled) return;
  run.disabled = true;
  byId('message').textContent = 'Running inspection…';
  const nextArgs = {sample: sample.value, reference: mode.value};
  try {
    report = await json('/api/report?' + new URLSearchParams({...nextArgs, run: 1}));
    requestArgs = nextArgs;
    byId('search').value = '';
    byId('filter').value = '';
    showReport();
    byId('message').textContent = report.reference_requested && report.mode !== 'reference-assisted'
      ? 'Reference alignment was unavailable. This run used CAD-only inspection.' : '';
  } catch (error) {
    byId('message').textContent = error.message;
  } finally {
    run.disabled = false;
  }
}

async function start() {
  try {
    samples = await json('/api/samples');
    const desired = samples.find(s => s.key === params.get('sample'));
    testCase.replaceChildren(...[...new Set(samples.map(s => s.case))].map(s => option(s, s)));
    testCase.value = desired?.case ?? samples[0].case;
    loadSamples();
    if (desired) sample.value = desired.key;
    setMode();
    if (!mode.options[1].disabled && params.get('reference') === '1') mode.value = '1';
    for (const [status, label] of Object.entries(labels)) byId('filter').append(option(label, status));
    await inspect();
  } catch (error) {
    byId('message').textContent = error.message;
  }
}

testCase.addEventListener('change', loadSamples);
sample.addEventListener('change', setMode);
byId('controls').addEventListener('submit', inspect);
byId('overlay').addEventListener('change', showPanels);
byId('search').addEventListener('input', () => report && showTable());
byId('filter').addEventListener('change', () => report && showTable());
start();
