// The race, the second reading and the copy buttons. Inline at the end of the page, so it runs
// before the first paint. The HTML arrives in the finished state; this rewinds it.
(function () {
  var race = document.querySelector('.race');
  var still = matchMedia('(prefers-reduced-motion: reduce)');
  if (race) {
    var tokens = Number(race.getAttribute('data-tokens'));
    var text = document.getElementById('answer').textContent;
    var scrub = race.querySelector('#clock');
    var clock = race.querySelector('.time b');
    var play = race.querySelector('.play');
    var waits = race.querySelector('#waits');
    var said = race.querySelector('[role="status"]');
    var panes = [].map.call(race.querySelectorAll('.pane[data-tps]'), function (el) {
      return {
        name: el.getAttribute('data-name'),
        tps: Number(el.getAttribute('data-tps')),
        ttft: Number(el.getAttribute('data-ttft')),
        el: el, out: el.querySelector('.out code'), bar: el.querySelector('.meter rect.fill'),
        status: el.querySelector('.state'), chars: -1, done: false
      };
    });
    var t = 0, end = 0, frame = 0, from = 0, began = 0, byHand = false;
    function secs(v) { return v.toFixed(1); }
    function begins(p) { return waits.checked ? p.ttft : 0; }
    function finishes(p) { return begins(p) + tokens / p.tps; }
    function set(node, value) { if (node.textContent !== value) node.textContent = value; }
    function render(now) {
      t = Math.max(0, Math.min(end, now));
      var done = 0, news = [];
      panes.forEach(function (p) {
        var part = Math.max(0, Math.min(1, (t - begins(p)) * p.tps / tokens));
        if (t >= finishes(p) - 0.0005) part = 1;
        var chars = Math.floor(text.length * part);
        // The cursor is part of the text: a pseudo element that moves each frame counts as layout shift.
        var tail = part === 1 ? '' : t < begins(p) ? '...' : '_';
        if (chars !== p.chars || tail !== p.tail) { p.chars = chars; p.tail = tail; p.out.textContent = text.slice(0, chars) + tail; }
        p.bar.setAttribute('width', (part * 100).toFixed(2) + '%');
        p.el.classList.toggle('done', part === 1);
        if (part === 1) {
          done++;
          set(p.status, tokens + ' tokens in ' + secs(finishes(p)) + ' s');
          if (!p.done) news.push(p.name + ' finished at ' + secs(finishes(p)) + ' seconds.');
        } else if (t < begins(p)) set(p.status, 'first word in ' + secs(begins(p) - t) + ' s');
        else set(p.status, Math.floor(tokens * part) + ' of ' + tokens + ' tokens');
        p.done = part === 1;
      });
      clock.textContent = secs(t);
      scrub.value = t;
      scrub.setAttribute('aria-valuetext', secs(t) + ' seconds, ' + done + ' of ' + panes.length + ' finished');
      // Spoken only for a race the reader started.
      if (byHand && frame && news.length) said.textContent = news.join(' ');
    }
    function button() {
      var state = frame ? 'Pause' : t >= end ? 'Replay' : 'Play';
      play.setAttribute('data-state', state.toLowerCase());
      set(play.querySelector('span'), state);
    }
    function stop() { cancelAnimationFrame(frame); frame = 0; button(); }
    function go(at) {
      cancelAnimationFrame(frame);
      from = at >= end ? 0 : at;
      began = 0;
      frame = requestAnimationFrame(function step(stamp) {
        if (!began) began = stamp;
        render(from + (stamp - began) / 1000);
        if (t < end) frame = requestAnimationFrame(step);
        else { frame = 0; button(); }
      });
      button();
    }
    function measure() {
      end = Math.ceil(Math.max.apply(null, panes.map(finishes)) * 10) / 10;
      scrub.max = end;
      race.querySelector('.end').textContent = secs(end);
      [].forEach.call(race.querySelectorAll('.ticks rect'), function (mark, i) {
        mark.setAttribute('x', (finishes(panes[i]) / end * 100).toFixed(2) + '%');
      });
    }
    play.addEventListener('click', function () {
      byHand = true;
      if (frame) stop(); else { said.textContent = ''; go(t); }
    });
    race.querySelector('.again').addEventListener('click', function () { byHand = true; said.textContent = ''; go(0); });
    scrub.addEventListener('input', function () { stop(); render(Number(scrub.value)); button(); });
    waits.addEventListener('change', function () {
      var running = !!frame;
      stop(); measure();
      if (still.matches) render(end); else if (running) go(0); else render(0);
      button();
    });
    still.addEventListener('change', function () { if (still.matches) { stop(); render(end); button(); } });
    measure();
    if (still.matches) { render(end); button(); }
    else { render(0); go(0); }
  }

  // The second reading: the same seven, ordered by what the reader chooses.
  var board = document.querySelector('.board');
  if (board) {
    var body = board.querySelector('.rows');
    var lead = board.querySelector('.lead');
    var rows = [].slice.call(body.children);
    var better = { speed: -1, wait: 1, quality: -1, cost: 1 };
    var words = { speed: 'speed', wait: 'wait for the first word', quality: 'quality', cost: 'cost' };
    var order = function (by, move) {
      var before = rows.map(function (r) { return r.getBoundingClientRect().top; });
      var sorted = rows.slice().sort(function (a, b) {
        return (a.getAttribute('data-' + by) - b.getAttribute('data-' + by)) * better[by] ||
          b.getAttribute('data-speed') - a.getAttribute('data-speed');
      });
      var top = Math.max.apply(null, rows.map(function (r) { return Number(r.getAttribute('data-' + by)); }));
      sorted.forEach(function (r) {
        body.appendChild(r);
        r.querySelector('.bar rect.fill').setAttribute('width', (r.getAttribute('data-' + by) / top * 100).toFixed(2) + '%');
      });
      board.setAttribute('data-by', by);
      [].forEach.call(board.querySelectorAll('[data-note]'), function (n) { n.hidden = n.getAttribute('data-note') !== by; });
      if (!move) return;
      var first = sorted[0];
      lead.textContent = 'Ordered by ' + words[by] + ': ' + first.querySelector('.who b').textContent + ' first, ' +
        first.querySelector('[data-col="' + by + '"]').textContent + '.';
      if (still.matches || !body.animate) return;
      rows.forEach(function (r, i) {
        var dy = before[i] - r.getBoundingClientRect().top;
        if (dy) r.animate([{ transform: 'translateY(' + dy + 'px)' }, { transform: 'none' }], { duration: 420, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' });
      });
    };
    board.addEventListener('change', function (e) { if (e.target.name === 'by') order(e.target.value, true); });
    var chosen = board.querySelector('input[name="by"]:checked');
    order(chosen ? chosen.value : 'speed', false);
  }

  [].forEach.call(document.querySelectorAll('.copy'), function (b) {
    b.addEventListener('click', function () {
      var el = document.getElementById(b.getAttribute('data-copy'));
      var label = b.querySelector('span');
      var told = function (word) {
        label.textContent = word;
        setTimeout(function () { label.textContent = 'Copy'; }, 1800);
      };
      if (!navigator.clipboard) return told('Select the text');
      navigator.clipboard.writeText(el.textContent).then(function () { told('Copied'); }, function () { told('Select the text'); });
    });
  });
})();
