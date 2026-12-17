type Variant = "default" | "primary" | "ghost" | "danger";

const VARIANTS: Record<Variant, string> = {
  default: "border border-line bg-panel-2 text-ink hover:border-accent hover:text-accent",
  primary: "border border-transparent bg-accent font-semibold text-white hover:bg-accent-d dark:text-slate-900",
  ghost: "border border-line bg-transparent text-muted hover:bg-panel-2 hover:text-ink",
  danger: "border border-transparent bg-transparent text-err hover:bg-err/10",
};

export function Button({
  variant = "default",
  small = false,
  className = "",
  type = "button",
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; small?: boolean }) {
  const size = small ? "px-3 py-1 text-xs" : "px-4 py-1.5 text-sm";
  return (
    <button
      type={type}
      {...props}
      className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full transition disabled:cursor-default disabled:opacity-50 ${VARIANTS[variant]} ${size} ${className}`}
    />
  );
}
