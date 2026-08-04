export function LoadingState({ label = "Loading..." }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 text-text-muted text-sm py-16 justify-center">
      <span className="w-3 h-3 rounded-full bg-brass animate-pulse" />
      {label}
    </div>
  );
}

export function ErrorState({ message }: { message: string }) {
  return (
    <div className="bg-warning-bg border border-brass-light text-warning px-4 py-3 rounded-[10px] text-[13.5px]">
      {message}
    </div>
  );
}
