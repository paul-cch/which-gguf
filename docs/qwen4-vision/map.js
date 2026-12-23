'use strict';

const $ = id => document.getElementById(id);
const images = {
  astronaut: ['Eileen Collins in an orange space suit', 'NASA, via scikit-image'],
  camera: ['A photographer with a camera on a tripod', 'Lav Varshney, CC0, via scikit-image'],
  hubble: ['An area of deep sky filled with distant galaxies', 'NASA, ESA and the XDF team, via scikit-image']
};
const bins = [0.999, 0.995, 0.99, 0.95, 0.90];
const colors = ['#183c3c', '#287167', '#69b6a8', '#cdf488', '#ffc64c', '#ff7960'];
const count = n => n.toLocaleString('en-US');
const sample = $('photo');
const file = $('file');
const canvas = $('map');
const ctx = canvas.getContext('2d');
const marks = [...document.querySelectorAll('.marker')];
let data, values, cols, rows, selected;

function show(i) {
  const x = i % cols;
  const y = Math.floor(i / cols);
  selected = i;
  for (const mark of marks) {
    mark.style.left = (100 * x / cols) + '%';
    mark.style.top = (100 * y / rows) + '%';
    mark.style.width = 100 / cols + '%';
    mark.style.height = 100 / rows + '%';
  }
  $('coordinate').textContent = 'Row ' + (y + 1) + ', column ' + (x + 1);
  $('score').textContent = values[i].toFixed(5);
  const position = $('coordinate').textContent + ', cosine ' + $('score').textContent;
  canvas.setAttribute('aria-valuenow', i + 1);
  canvas.setAttribute('aria-valuetext', position);
}

function lowest() {
  show(values.indexOf(Math.min(...values)));
}

function render() {
  const key = sample.value;
  const entry = data[key];
  ({cols, rows} = entry);
  values = entry.models[file.value];
  const photo = $('example');
  photo.src = key + '.webp';
  photo.alt = images[key][0];
  $('credit').textContent = images[key][1];
  canvas.width = cols * 32;
  canvas.height = rows * 32;
  canvas.setAttribute('aria-valuemax', values.length);
  $('planes').style.setProperty('--ratio', cols + '/' + rows);
  $('grid-size').textContent = cols + ' × ' + rows;
  $('average').textContent = (values.reduce((a, b) => a + b, 0) / values.length).toFixed(5);
  $('lowest').textContent = Math.min(...values).toFixed(5);
  $('affected').textContent = count(values.filter(v => v < 0.99).length) + ' of ' + count(values.length);
  ctx.fillStyle = '#0e312c';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  values.forEach((v, i) => {
    const index = bins.findIndex(threshold => v >= threshold);
    ctx.fillStyle = colors[index === -1 ? colors.length - 1 : index];
    ctx.fillRect((i % cols) * 32, Math.floor(i / cols) * 32, 30, 30);
  });
  lowest();
}

function point(event) {
  const box = event.currentTarget.getBoundingClientRect();
  const x = Math.floor(cols * (event.clientX - box.left) / box.width);
  const y = Math.floor(rows * (event.clientY - box.top) / box.height);
  if (x >= 0 && x < cols && y >= 0 && y < rows) show(y * cols + x);
}

function setup(maps) {
  data = maps;
  sample.addEventListener('change', render);
  file.addEventListener('change', render);
  $('jump').addEventListener('click', lowest);
  for (const area of [canvas, $('example')]) {
    area.addEventListener('pointermove', e => {
      if (e.pointerType === 'mouse') point(e);
    });
    area.addEventListener('pointerdown', point);
  }
  canvas.addEventListener('keydown', e => {
    const moves = {
      ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols,
      Home: -selected, End: values.length - 1 - selected
    };
    if (!Object.hasOwn(moves, e.key)) return;
    e.preventDefault();
    show(Math.min(values.length - 1, Math.max(0, selected + moves[e.key])));
  });
  render();
  $('loading').hidden = true;
  $('interactive').hidden = false;
}

fetch('maps.json').then(response => {
  if (!response.ok) throw new Error('Could not load maps');
  return response.json();
}).then(setup).catch(() => {
  $('loading').textContent = 'The comparison could not load. Read the results table and download the measurements below.';
});
