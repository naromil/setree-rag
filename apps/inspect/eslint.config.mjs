// Flat config for the setr-inspect Bun+TypeScript sources and the served
// page script.
// Recommended sets only (no type-aware rules): keeps `bun run lint` fast with
// no project-service setup. `Bun` is a runtime global via @types/bun, so it is
// declared readonly for src/ and tests/; public/app.js runs in the browser.
import js from "@eslint/js";
import globals from "globals";
import tseslint from "typescript-eslint";

export default tseslint.config(
    { ignores: ["node_modules/", "dist/"] },
    js.configs.recommended,
    ...tseslint.configs.recommended,
    {
        files: ["src/**/*.ts", "tests/**/*.ts"],
        languageOptions: {
            globals: { ...globals.node, Bun: "readonly" },
        },
    },
    {
        files: ["public/**/*.js"],
        languageOptions: {
            globals: { ...globals.browser },
        },
    },
);
