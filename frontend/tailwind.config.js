/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        studio: {
          bg: "#090b10",
          surface: "#11151f",
          elevated: "#171c29",
          border: "#232a3b",
          accent: "#6366f1",
          accentHover: "#818cf8",
        },
      },
    },
  },
  plugins: [],
};
