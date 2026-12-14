export function Logo({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 40 40" aria-hidden="true" className={className} fill="none">
      <path
        d="M5 20a15 15 0 0 1 30 0"
        stroke="var(--fg-accent)"
        strokeWidth="4"
        strokeLinecap="round"
      />
      <path
        d="M35 20a15 15 0 0 1-30 0"
        stroke="var(--fg-success)"
        strokeWidth="4"
        strokeDasharray="4.5 3"
      />
      <circle cx="20" cy="20" r="5.5" stroke="var(--fg-accent)" strokeWidth="2.5" />
    </svg>
  )
}
