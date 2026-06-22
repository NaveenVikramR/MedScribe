import { Routes, Route } from "react-router-dom";
import { AppLayout } from "./components/layout/AppLayout";
import { UploadPage } from "./pages/UploadPage";
import { ResultsPage } from "./pages/ResultsPage";
import { AuditPage } from "./pages/AuditPage";
import { DemoPage } from "./pages/DemoPage";

function App() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route path="/" element={<UploadPage />} />
        <Route path="/results/:caseId" element={<ResultsPage />} />
        <Route path="/results/:caseId/audit" element={<AuditPage />} />
        <Route path="/demo" element={<DemoPage />} />
      </Route>
    </Routes>
  );
}

export default App;
