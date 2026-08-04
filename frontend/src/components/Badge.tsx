import clsx from "clsx";

type BadgeVariant = "Dropout" | "Enrolled" | "Graduate" | "danger" | "warning" | "success";

const VARIANT_CLASSES: Record<BadgeVariant, string> = {
  Dropout: "bg-danger-bg text-danger",
  danger: "bg-danger-bg text-danger",
  Enrolled: "bg-warning-bg text-warning",
  warning: "bg-warning-bg text-warning",
  Graduate: "bg-success-bg text-success",
  success: "bg-success-bg text-success",
};

export function Badge({
  variant,
  children,
  className,
}: {
  variant: BadgeVariant;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <span
      className={clsx(
        "inline-block px-2.5 py-0.5 rounded-full text-[11.5px] font-semibold",
        VARIANT_CLASSES[variant],
        className
      )}
    >
      {children}
    </span>
  );
}
