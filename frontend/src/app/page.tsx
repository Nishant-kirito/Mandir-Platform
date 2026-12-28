import Link from "next/link";

const STUDIOS = [
  {
    href: "/mandirs",
    name: "Mandirs",
    text: "Turn a photo of a mandir into an editable design, cut list, quote and CNC files.",
    needs: "Needs the production server running",
    art: (
      <svg viewBox="0 0 120 80" className="h-28 w-full" aria-hidden>
        <path d="M60 8c10 10 20 14 24 24H36c4-10 14-14 24-24z" fill="#d97706" />
        <path d="M28 32h64v6H28zM32 38h7v26h-7zM81 38h7v26h-7zM24 64h72v8H24z" fill="#92400e" />
        <path d="M46 64V50a14 14 0 0 1 28 0v14z" fill="#fcd34d" />
      </svg>
    ),
  },
  {
    href: "/signs",
    name: "Signs",
    text: "Place a true-to-size sign on a storefront photo, see it day and night, and print a customer proof.",
    needs: "Works in the browser",
    art: (
      <svg viewBox="0 0 120 80" className="h-28 w-full" aria-hidden>
        <path d="M18 12h84v24H18z" fill="#1e293b" />
        <text x="60" y="30" textAnchor="middle" fontSize="17" fontWeight="800" fill="#fcd34d" letterSpacing="2">OPEN</text>
        <path d="M22 40h76v32H22z" fill="#cbd5e1" />
        <path d="M28 46h22v26H28zM70 46h22v26H70z" fill="#94a3b8" />
        <path d="M53 46h14v26H53z" fill="#475569" />
      </svg>
    ),
  },
];

export default function Home() {
  return (
    <main className="min-h-screen bg-slate-50 text-slate-900 flex items-center justify-center px-6 py-12">
      <div className="w-full max-w-4xl">
        <h1 className="text-3xl font-semibold tracking-tight text-center">What are you making?</h1>
        <div className="mt-10 grid gap-6 sm:grid-cols-2">
          {STUDIOS.map((s) => (
            <Link
              key={s.href}
              href={s.href}
              className="block rounded-2xl border border-slate-200 bg-white p-8 shadow-sm transition hover:border-amber-500 hover:shadow-md focus-visible:outline focus-visible:outline-2 focus-visible:outline-amber-600"
            >
              {s.art}
              <h2 className="mt-6 text-xl font-semibold">{s.name}</h2>
              <p className="mt-2 text-slate-600">{s.text}</p>
              <p className="mt-4 text-xs text-slate-500">{s.needs}</p>
            </Link>
          ))}
        </div>
      </div>
    </main>
  );
}
