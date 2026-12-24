(function () {
  // Stores only 'light' or 'dark' under pm-theme (the mivehchi.app key); anything else is removed and
  // the system decides.
  var KEY = 'pm-theme';
  var root = document.documentElement;
  var os = matchMedia('(prefers-color-scheme: dark)');
  root.classList.replace('no-js', 'js');
  function read() {
    try {
      var v = localStorage.getItem(KEY);
      if (v === 'light' || v === 'dark') return v;
      if (v !== null) localStorage.removeItem(KEY);
    } catch (e) {}
    return 'system';
  }
  var mode = read();
  function apply() {
    var dark = mode === 'dark' || (mode === 'system' && os.matches);
    root.setAttribute('data-theme', dark ? 'dark' : 'light');
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.content = dark ? '#0d0e11' : '#f3f1ec';
    var radios = document.querySelectorAll('input[name="theme"]');
    for (var i = 0; i < radios.length; i++) radios[i].checked = radios[i].value === mode;
  }
  apply();
  os.addEventListener('change', apply);
  addEventListener('storage', function (e) {
    if (e.key === KEY) { mode = read(); apply(); }
  });
  document.addEventListener('DOMContentLoaded', apply);
  document.addEventListener('change', function (e) {
    if (e.target.name !== 'theme') return;
    mode = e.target.value;
    try {
      if (mode === 'system') localStorage.removeItem(KEY);
      else localStorage.setItem(KEY, mode);
    } catch (err) {}
    apply();
  });
})();
