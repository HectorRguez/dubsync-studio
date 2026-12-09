/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Schibsted Grotesk Variable"', "system-ui", "sans-serif"],
        mono: ['"IBM Plex Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        // The studio palette: deep navy surfaces with an indigo accent.
        canvas: "#090b10",
        surface: "#11151f",
        tint: "#171c29",
        well: "#1e2536",
        inset: "#0c0f17",
        line: "#232a3b",
        "line-strong": "#36405a",
        fg: "#f1f5f9",
        muted: "#94a3b8",
        accent: {
          DEFAULT: "#6366f1",
          bright: "#818cf8",
          deep: "#4f46e5",
          soft: "#6366f126",
          text: "#c7d2fe",
        },
        // The screening room: the darkest surface, reserved for picture and logs.
        screen: {
          DEFAULT: "#05070b",
          raised: "#0d1018",
          line: "#232a3b",
          text: "#f1f5f9",
          muted: "#94a3b8",
        },
        good: { DEFAULT: "#6ee7b7", tint: "#10b98122" },
        warn: { DEFAULT: "#fcd34d", tint: "#f59e0b22" },
        danger: { DEFAULT: "#fda4af", tint: "#f43f5e22" },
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
