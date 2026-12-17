"use client";

import { Brain, Database, Languages } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { ThemeToggle } from "@/components/ThemeToggle";
import { api, type ModelInfo } from "@/lib/api";

const NAV = [
  { href: "/", label: "Глоссирование", icon: Languages },
  { href: "/dataset", label: "Датасет", icon: Database },
  { href: "/model", label: "Модель", icon: Brain },
];

function isActive(pathname: string, href: string) {
  const path = pathname.replace(/\/$/, "") || "/";
  return href === "/" ? path === "/" : path === href || path.startsWith(`${href}/`);
}

function ModelBadge({ info }: { info: ModelInfo | null | undefined }) {
  if (info === undefined) return null;
  const [color, text] =
    info === null
      ? ["bg-err", "Сервер недоступен"]
      : !info.trained
        ? ["bg-warn", "Модель не обучена"]
        : info.dataset_changed
          ? ["bg-warn", "Датасет изменён"]
          : ["bg-ok", "Модель готова"];
  return (
    <Link
      href="/model"
      className="flex items-center gap-2 rounded-md px-2.5 py-1.5 text-xs text-muted hover:bg-panel-2"
      title="Состояние модели"
    >
      <span className={`h-2 w-2 shrink-0 rounded-full ${color}`} />
      <span className="hidden md:inline">{text}</span>
    </Link>
  );
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [info, setInfo] = useState<ModelInfo | null | undefined>(undefined);

  useEffect(() => {
    let alive = true;
    const load = () =>
      api
        .model()
        .then((m) => alive && setInfo(m))
        .catch(() => alive && setInfo(null));
    load();
    const t = setInterval(load, 15000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [pathname]);

  const item =
    "flex items-center gap-2.5 rounded-md px-2.5 py-1.5 text-sm transition hover:bg-panel-2";
  return (
    <div className="flex min-h-screen flex-col md:flex-row">
      <aside className="sticky top-0 z-40 flex shrink-0 items-center gap-1 border-b border-line bg-panel px-3 py-2 md:h-screen md:w-56 md:flex-col md:items-stretch md:border-r md:border-b-0 md:py-4">
        <Link href="/" className="mr-2 flex items-center gap-2 px-2.5 font-semibold md:mr-0 md:mb-5">
          <span className="grid h-7 w-7 place-items-center rounded-lg bg-accent text-xs text-white dark:text-slate-900">
            sb
          </span>
          <span className="hidden sm:inline">sb-glosser</span>
        </Link>
        <nav className="flex gap-1 md:flex-col">
          {NAV.map(({ href, label, icon: Icon }) => (
            <Link
              key={href}
              href={href}
              className={`${item} ${isActive(pathname, href) ? "bg-accent/10 font-medium text-accent" : "text-ink"}`}
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span className="hidden sm:inline">{label}</span>
            </Link>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-1 md:mt-auto md:ml-0 md:flex-col md:items-stretch">
          <ModelBadge info={info} />
          <ThemeToggle className={`${item} cursor-pointer text-muted`} />
        </div>
      </aside>
      <div className="min-w-0 flex-1">{children}</div>
    </div>
  );
}
