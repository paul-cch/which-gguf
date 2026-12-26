'use strict';
document.documentElement.dataset.surface = location.protocol === 'chrome-extension:' ?
  'popup' : window.self !== window.top ? 'embed' : 'page';
