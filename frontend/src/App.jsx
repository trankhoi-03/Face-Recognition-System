import React, { useState } from 'react';
import Register from './components/Register';
import Attendance from './components/Attendance';

function App() {
  const [mode, setMode] = useState('attendance'); // 'attendance' or 'register'

  return (
    <div style={{ textAlign: 'center', fontFamily: 'Arial, sans-serif' }}>
      <nav style={{ padding: '20px', background: '#333', color: 'white', marginBottom: '20px' }}>
        <h1>🏢 Face Recognition System</h1>
        <div>
          <button 
            onClick={() => setMode('attendance')} 
            style={mode === 'attendance' ? activeBtn : btn}
          >
            Kiosk Mode
          </button>
          <button 
            onClick={() => setMode('register')} 
            style={mode === 'register' ? activeBtn : btn}
          >
            Register New User
          </button>
        </div>
      </nav>

      {/* Render the selected component */}
      {mode === 'attendance' ? <Attendance /> : <Register />}
      
    </div>
  );
}

const btn = { padding: '10px 20px', margin: '0 10px', cursor: 'pointer', background: '#555', color: 'white', border: 'none' };
const activeBtn = { ...btn, background: '#007BFF', fontWeight: 'bold' };

export default App;