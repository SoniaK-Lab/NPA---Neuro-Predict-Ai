import { Suspense, lazy } from 'react'
import { Routes, Route, Navigate } from 'react-router-dom'
import Layout from './components/Layout'
import LoginPage from './pages/LoginPage'
import DashboardPage from './pages/DashboardPage'
import PatientsPage from './pages/PatientsPage'
import PatientDetailPage from './pages/PatientDetailPage'
import PredictionPage from './pages/PredictionPage'
import PredictionResultPage from './pages/PredictionResultPage'

// Lazy-loaded pages keep the unified application shell lightweight.
const ReportsPage = lazy(() => import('./pages/ReportsPage'))
const LongitudinalPage = lazy(() => import('./pages/LongitudinalPage'))
const PopulationAnalysisPage = lazy(() => import('./pages/PopulationAnalysisPage'))
const ModelManagementPage = lazy(() => import('./pages/ModelManagementPage'))
const SettingsPage = lazy(() => import('./pages/SettingsPage'))

function PageLoader() {
  return (
    <div className="flex min-h-[200px] items-center justify-center" role="status" aria-label="Loading page">
      <div className="inline-block h-10 w-10 animate-spin rounded-full border-4 border-primary-600 border-t-transparent" />
      <span className="sr-only">Loading...</span>
    </div>
  )
}

function App() {
  return (
    <Suspense fallback={<PageLoader />}>
      <Routes>
        <Route path="/login" element={<LoginPage />} />
        <Route path="/" element={<Layout />}>
          <Route index element={<DashboardPage />} />
          <Route path="patients" element={<PatientsPage />} />
          <Route path="patients/:id" element={<PatientDetailPage />} />
          <Route path="predictions/new" element={<PredictionPage />} />
          <Route path="predictions/:id" element={<PredictionResultPage />} />
          <Route path="reports" element={<ReportsPage />} />
          <Route path="longitudinal" element={<LongitudinalPage />} />
          <Route path="population" element={<PopulationAnalysisPage />} />
          <Route path="models" element={<ModelManagementPage />} />
          <Route path="settings" element={<SettingsPage />} />
        </Route>

        {/* Compatibility redirects keep older dashboard bookmarks inside the
            single supported frontend instead of opening a second application. */}
        <Route path="/admin" element={<Navigate to="/" replace />} />
        <Route path="/admin/reports" element={<Navigate to="/reports" replace />} />
        <Route path="/admin/longitudinal" element={<Navigate to="/longitudinal" replace />} />
        <Route path="/admin/disease-tracking" element={<Navigate to="/longitudinal" replace />} />
        <Route path="/admin/data-fusion" element={<Navigate to="/reports" replace />} />
        <Route path="/admin/models" element={<Navigate to="/models" replace />} />
        <Route path="/admin/settings" element={<Navigate to="/settings" replace />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Suspense>
  )
}

export default App
