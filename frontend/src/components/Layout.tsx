import { useState } from 'react'
import { NavLink, Outlet, useNavigate } from 'react-router-dom'
import { useAuthStore } from '../services/auth'

const navigation = [
  {
    label: 'Workspace',
    items: [
      { to: '/', label: 'Overview', icon: '▦', end: true },
      { to: '/patients', label: 'Patients', icon: '♙' },
      { to: '/predictions/new', label: 'New prediction', icon: '⌁' },
    ],
  },
  {
    label: 'Research & insights',
    items: [
      { to: '/reports', label: 'Reports', icon: '▤' },
      { to: '/longitudinal', label: 'Longitudinal tracking', icon: '↗' },
      { to: '/population', label: 'Population analysis', icon: '◉' },
      { to: '/models', label: 'Model management', icon: '⚙' },
    ],
  },
  {
    label: 'Configuration',
    items: [{ to: '/settings', label: 'Settings', icon: '☷' }],
  },
]

export default function Layout() {
  const { user, logout } = useAuthStore()
  const navigate = useNavigate()
  const [mobileOpen, setMobileOpen] = useState(false)

  const handleLogout = () => {
    logout()
    setMobileOpen(false)
    navigate('/login')
  }

  const closeMenu = () => setMobileOpen(false)
  const initial = user?.full_name?.trim()?.charAt(0).toUpperCase() || 'U'

  return (
    <div className="min-h-screen bg-gray-50 lg:flex">
      {mobileOpen && (
        <button
          type="button"
          aria-label="Close navigation"
          onClick={closeMenu}
          className="fixed inset-0 z-30 bg-gray-950/50 lg:hidden"
        />
      )}

      <aside
        id="primary-navigation"
        className={`fixed inset-y-0 left-0 z-40 flex w-72 flex-col bg-primary-950 text-white shadow-xl transition-transform duration-200 lg:static lg:z-auto lg:min-h-screen lg:translate-x-0 lg:shadow-none ${mobileOpen ? 'translate-x-0' : '-translate-x-full'}`}
      >
        <div className="border-b border-white/10 px-6 py-6">
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-primary-700 text-2xl" aria-hidden="true">🧠</div>
            <div>
              <h1 className="text-lg font-bold tracking-tight">NeuroPredict-AI</h1>
              <p className="mt-0.5 text-xs text-primary-200">Clinical research workspace</p>
            </div>
          </div>
        </div>

        <nav aria-label="Main navigation" className="flex-1 space-y-7 overflow-y-auto px-4 py-6">
          {navigation.map((group) => (
            <section key={group.label}>
              <h2 className="mb-2 px-3 text-[11px] font-semibold uppercase tracking-[0.16em] text-primary-300">{group.label}</h2>
              <div className="space-y-1">
                {group.items.map((item) => (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    end={item.end}
                    onClick={closeMenu}
                    className={({ isActive }) =>
                      `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-white ${isActive ? 'bg-primary-700 text-white shadow-sm' : 'text-primary-100 hover:bg-primary-800 hover:text-white'}`
                    }
                  >
                    <span className="w-5 text-center text-base" aria-hidden="true">{item.icon}</span>
                    {item.label}
                  </NavLink>
                ))}
              </div>
            </section>
          ))}
        </nav>

        <div className="border-t border-white/10 p-4">
          <div className="mb-3 flex items-center gap-3 px-2">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-primary-700 text-sm font-semibold">{initial}</div>
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm font-medium">{user?.full_name || 'Signed-in user'}</p>
              <p className="truncate text-xs capitalize text-primary-300">{user?.role || 'User'}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={handleLogout}
            className="w-full rounded-lg border border-white/10 px-3 py-2.5 text-left text-sm text-primary-100 transition hover:bg-primary-800 hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-white"
          >
            Sign out
          </button>
        </div>
      </aside>

      <div className="min-w-0 flex-1">
        <header className="sticky top-0 z-20 flex h-16 items-center gap-4 border-b border-gray-200 bg-white/95 px-4 backdrop-blur sm:px-6 lg:hidden">
          <button
            type="button"
            aria-label="Open navigation"
            aria-controls="primary-navigation"
            aria-expanded={mobileOpen}
            onClick={() => setMobileOpen(true)}
            className="rounded-lg border border-gray-200 px-3 py-2 text-sm text-gray-700 hover:bg-gray-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500"
          >
            ☰
          </button>
          <span className="font-semibold text-gray-900">NeuroPredict-AI</span>
        </header>
        <main className="min-h-screen min-w-0">
          <div className="mx-auto w-full max-w-[1600px] p-4 sm:p-6 lg:p-8">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  )
}
