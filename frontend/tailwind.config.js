/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Schibsted Grotesk Variable"', "system-ui", "sans-serif"],
        serif: ['"Newsreader Variable"', "Georgia", "serif"],
        mono: ['"IBM Plex Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        // Script paper and the ink on it.
        paper: "#f6f4ee",
        sheet: "#ffffff",
        ink: "#191713",
        muted: "#6a645a",
        line: "#e2ded3",
        "line-strong": "#bdb6a6",
        tint: "#eeebe3",
        well: "#e2ded4",
        // The highlighter an actor runs over their lines; also subtitle yellow.
        marker: { DEFAULT: "#ffd84a", soft: "#fff3bf", edge: "#c9a41c", deep: "#735800" },
        // The screening room: the only dark surface, reserved for picture.
        screen: {
          DEFAULT: "#16140f",
          raised: "#25221b",
          line: "#3b372e",
          text: "#ece7da",
          muted: "#a39c8c",
        },
        good: { DEFAULT: "#1f6b4a", tint: "#e4f1ea" },
        danger: { DEFAULT: "#b3261e", tint: "#fbe7e4" },
      },
      borderRadius: {
        key: "6px",
        card: "10px",
      },
      maxWidth: {
        page: "1120px",
      },
    },
  },
  plugins: [],
};
