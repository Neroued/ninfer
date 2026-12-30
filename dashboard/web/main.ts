import { createApp } from 'vue';
import 'uplot/dist/uPlot.min.css';
import './styles/tokens.css';
import './styles/base.css';
import './styles/layout.css';
import { hydrateThemes } from './theme.js';
import App from './App.vue';

hydrateThemes();
createApp(App).mount('#app');
