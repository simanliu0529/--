# PowerShell 一行创建
@"
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
});
"@ | Set-Content -Path "I:\做特征向量 (2)\frontend\vite.config.js" -Encoding UTF8