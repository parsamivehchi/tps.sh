// The 404 page's toy: a model that "answers" at 0.0 tokens a second and a command line. Inline in
// the 404 only. Nothing typed or asked is ever written as HTML.
(function () {
  var box = document.querySelector('.model');
  if (!box) return;
  var log = box.querySelector('.log'), input = box.querySelector('input'), typed = box.querySelector('[data-typed]');
  var count = box.querySelector('[data-count]'), go = document.querySelector('[data-go]');
  var home = go.getAttribute('href'), total = box.dataset.tokens, models = box.dataset.models;
  var sections = { results: 'results', measures: 'measures', run: 'run' };
  var names = { results: 'Results', measures: 'How it was measured', run: 'Run it yourself' };

  function line(text, mine) {
    var p = document.createElement('p');
    p.textContent = text;
    if (mine) p.className = 'mine';
    log.appendChild(p);
    while (log.children.length > 5) log.removeChild(log.firstChild);
  }

  function run(raw) {
    var c = raw.trim().toLowerCase().replace(/\s+/g, ' ');
    if (!c) return;
    line('> ' + raw.trim().slice(0, 40), true);
    var a = c.split(' ');
    if (c === 'help') line('ls   cd <name>   cat 404.txt   speed   clear');
    else if (c === 'ls') line('results/  measures/  run/  404.txt');
    else if (a[0] === 'cd') {
      var to = (a[1] || '~').replace(/\/$/, '');
      if (to === '~' || to === '..' || to === '' || to === 'home') {
        go.textContent = 'Back to tps.sh';
        go.href = home;
        line('ok. The button goes home.');
      } else if (sections.hasOwnProperty(to)) {
        go.textContent = 'Open ' + to;
        go.href = home + '#' + sections[to];
        go.classList.add('lit');
        line('ok. The button opens ' + to + '.');
      } else line('cd: no such section. Try ls.');
    } else if (c === 'cat 404.txt') line('That page does not exist. This one took 0.0 tok/s to say so.');
    else if (c === 'speed') line('0.0 tok/s here. All ' + models + ' models on the front page are faster.');
    else if (c === 'clear') log.textContent = '';
    else if (a[0] === 'sudo') line('Nice try. There is still no page.');
    else line('command not found. Type help.');
  }

  box.addEventListener('click', function (e) {
    var b = e.target.closest('[data-c]');
    if (b) run(b.dataset.c);
  });
  input.addEventListener('keydown', function (e) {
    if (e.key !== 'Enter') return;
    e.preventDefault();
    // Enter on an empty line takes the way the button shows.
    if (!input.value.trim()) return go.click();
    run(input.value);
    input.value = '';
  });

  // The asked address: a log line, as text. The error file's own address says nothing.
  var path = location.pathname;
  if (!/^(\/tps)?\/404(\.html)?$/.test(path)) {
    line('GET ' + path.slice(0, 60) + '  404', true);
    var first = path.replace(/^\/tps(?=\/|$)/, '').split('/')[1] || '';
    var close = { results: 'results', result: 'results', measures: 'measures', measure: 'measures', method: 'measures', run: 'run', install: 'run', setup: 'run' };
    var word = first.toLowerCase().replace(/\.html?$/, '');
    // Own keys only: /constructor or /__proto__ must not reach Object's built-ins.
    var near = close.hasOwnProperty(word) ? close[word] : null;
    if (near) {
      var lead = document.querySelector('[data-lead]'), a = document.createElement('a');
      a.href = home + '#' + near;
      a.textContent = names[near];
      lead.textContent = 'That page does not exist. Did you mean ';
      lead.appendChild(a);
      lead.appendChild(document.createTextNode('?'));
    }
  }

  // The sentence it promised, one letter every 1.4 seconds. It never gets to the page.
  var full = typed.dataset.full, n = typed.textContent.length;
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  var timer = setInterval(function () {
    if (document.hidden) return;
    typed.textContent = full.slice(0, ++n);
    count.textContent = Math.ceil(n / 5);
    if (n >= full.length) clearInterval(timer);
  }, 1400);
})();
