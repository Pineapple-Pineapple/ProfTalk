import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  base: '/projects/proftalk/',
  plugins: [react()],
  server: {
    proxy: {
      '/projects/proftalk/api': {
        target: 'http://localhost:8000',
        rewrite: (path) => path.replace(/^\/projects\/proftalk/, ''),
      },
    },
  },
})
