import type { Config } from "tailwindcss";
const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: { 950: "#060b16", 900: "#0a1222", 800: "#101b30", 700: "#1a2740" },
        accent: { DEFAULT: "#2dd4bf", dim: "#14b8a6" },
        risk: { high: "#ef4a4a", low: "#2fb67c", unsure: "#f5b83d" },
      },
      fontFamily: { sans: ["ui-sans-serif", "system-ui", "Segoe UI", "Inter", "sans-serif"] },
    },
  },
  plugins: [],
};
export default config;
