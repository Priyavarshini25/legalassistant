/**
 * App.jsx — updated routing
 *   /         → LandingPage (protected)
 *   /chat     → ChatPage    (protected)
 *   /login    → Login       (public)
 *   /register → Register    (public)
 */
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { ThemeProvider } from "./context/ThemeContext";
import LandingPage from "./pages/LandingPage";
import ChatPage    from "./pages/ChatPage";
import Login       from "./pages/Login";
import Register    from "./pages/Register";

const isAuthenticated = () => !!localStorage.getItem("access_token");

function ProtectedRoute({ children }) {
  return isAuthenticated() ? children : <Navigate to="/login" replace />;
}
function PublicRoute({ children }) {
  return !isAuthenticated() ? children : <Navigate to="/" replace />;
}

export default function App() {
  return (
    <ThemeProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/login"    element={<PublicRoute><Login /></PublicRoute>} />
          <Route path="/register" element={<PublicRoute><Register /></PublicRoute>} />
          <Route path="/"         element={<ProtectedRoute><LandingPage /></ProtectedRoute>} />
          <Route path="/chat"     element={<ProtectedRoute><ChatPage /></ProtectedRoute>} />
          <Route path="*"         element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </ThemeProvider>
  );
}