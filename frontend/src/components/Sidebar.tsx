"use client";

import Link from "next/link";
import Image from "next/image";
import { usePathname } from "next/navigation";
import { LayoutDashboard, ClipboardList, BarChart3 } from "lucide-react";

const NAV_ITEMS = [
  { href: "/", label: "Dashboard", icon: LayoutDashboard },
  { href: "/predict", label: "Predict", icon: ClipboardList },
  { href: "/analytics", label: "Analytics", icon: BarChart3 },
];

export default function Sidebar() {
  const pathname = usePathname();

  return (
    <aside className="w-[240px] shrink-0 bg-ink text-[#E9E6DC] flex flex-col p-7 sticky top-0 h-screen">
      <div className="flex items-center gap-3 mb-10">
        <div className="w-10 h-10 rounded-full overflow-hidden border border-brass-light flex items-center justify-center bg-white">
          <Image
            src="/logo1.png"
            alt="Beacon Logo"
            width={40}
            height={40}
            className="object-cover"
          />
        </div>

        <div className="flex flex-col leading-tight">
          <span className="font-display font-semibold text-base text-white">
            Beacon
          </span>
          <span className="text-[11px] tracking-wider uppercase text-brass-light">
            Student Success
          </span>
        </div>
      </div>

      <nav className="flex flex-col gap-1 flex-1">
        {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
          const active = pathname === href;

          return (
            <Link
              key={href}
              href={href}
              className={`flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                active
                  ? "bg-brass-light/15 text-brass-light"
                  : "text-[#C7C3B6] hover:bg-white/5 hover:text-white"
              }`}
            >
              <Icon size={16} strokeWidth={2} />
              {label}
            </Link>
          );
        })}
      </nav>

      <div className="mt-auto">
        <div className="text-[11px] text-[#B9B4A5] flex items-center gap-2 px-3 py-2.5 border border-white/10 rounded-lg">
          <span className="w-1.5 h-1.5 rounded-full bg-teal inline-block" />
          Beacon AI Backend
        </div>
      </div>
    </aside>
  );
}