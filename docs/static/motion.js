(() => {
  const motion = matchMedia('(prefers-reduced-motion: no-preference)');
  const root = document.documentElement;
  root.classList.add('js');

  for (const code of document.querySelectorAll('pre > code')) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'copy';
    button.textContent = 'Copy';
    button.setAttribute('aria-live', 'polite');
    code.after(button);
    let reset;
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        button.textContent = 'Copied';
        button.classList.add('copied');
      } catch {
        // Clipboard access can be blocked on a local preview or by permissions.
        getSelection().selectAllChildren(code);
        button.textContent = 'Selected';
        button.classList.remove('copied');
      }
      clearTimeout(reset);
      reset = setTimeout(() => {
        button.textContent = 'Copy';
        button.classList.remove('copied');
      }, 1600);
    });
  }

  const progress = document.querySelector('.progress');
  const links = [...document.querySelectorAll('.toc a')];
  const headings = links.map(link => document.getElementById(link.hash.slice(1)));
  let current, pending;
  function update() {
    pending = false;
    const end = root.scrollHeight - innerHeight;
    const fraction = end > 0 ? Math.min(1, Math.max(0, scrollY / end)) : 0;
    // At the end, even a short final section gets its turn.
    let index = headings.length - 1;
    if (scrollY < end - 1) {
      const line = Math.max(130, innerHeight * .22);
      while (index > 0 && headings[index].getBoundingClientRect().top > line) index--;
    }
    if (motion.matches) progress.style.setProperty('--read', fraction);
    if (current !== links[index]) {
      current?.removeAttribute('aria-current');
      current = links[index];
      current?.setAttribute('aria-current', 'location');
    }
  }
  function schedule() {
    if (!pending) requestAnimationFrame(update);
    pending = true;
  }
  addEventListener('scroll', schedule, { passive: true });
  addEventListener('resize', schedule);
  motion.addEventListener('change', schedule);
  update();

  const cards = '.card, .anatomy-card, .metric, .figure-card';
  for (const card of document.querySelectorAll(cards + ', .forge')) {
    const sheen = document.createElement('span');
    sheen.className = 'sheen';
    card.prepend(sheen);
    let frame;
    card.addEventListener('pointermove', event => {
      if (!motion.matches || event.pointerType === 'touch') return;
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const rect = card.getBoundingClientRect();
        card.style.setProperty('--mx', (event.clientX - rect.left) + 'px');
        card.style.setProperty('--my', (event.clientY - rect.top) + 'px');
      });
    });
  }

  if (!('IntersectionObserver' in window)) return;
  const targets = document.querySelectorAll(cards +
    ', article > h2, article > h3, article > h2 + p, section, blockquote, .warning, .warnings > .ward');
  const observer = new IntersectionObserver(entries => {
    let group, delay;
    for (const { target, isIntersecting } of entries) {
      if (!isIntersecting) continue;
      delay = group === target.parentElement ? delay + 60 : 0;
      group = target.parentElement;
      target.style.setProperty('--delay', delay + 'ms');
      target.classList.add('is-visible');
      observer.unobserve(target);
    }
  });
  function observe() {
    observer.disconnect();
    if (!motion.matches) return;
    for (const target of targets) {
      if (target.classList.contains('is-visible')) continue;
      observer.observe(target);
      target.classList.add('reveal');
    }
  }
  motion.addEventListener('change', observe);
  observe();
})();
