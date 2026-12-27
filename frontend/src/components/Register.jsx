import React, { useState, useRef } from 'react';
import axios from 'axios';
import Webcam from 'react-webcam';

const Register = () => {
  const webcamRef = useRef(null);
  const [name, setName] = useState('');
  const [adminKey, setAdminKey] = useState('');
  const [message, setMessage] = useState('');

  const registerUser = async () => {
    if (!name) {
      setMessage("Please enter a name first!");
      return;
    }
    if (!adminKey) {
      setMessage("Please enter the admin key.");
      return;
    }

    // 1. Capture the image from webcam
    const imageSrc = webcamRef.current.getScreenshot();
    
    // 2. Convert base64 image to a file blob
    const blob = await (await fetch(imageSrc)).blob();
    
    // 3. Prepare Form Data
    const formData = new FormData();
    formData.append('name', name);
    formData.append('admin_key', adminKey);
    formData.append('image', blob, 'register.jpg');

    try {
      setMessage("Sending data...");
      const response = await axios.post('http://127.0.0.1:5000/register', formData);
      setMessage(response.data.message);
      setName(''); // Clear input
    } catch (error) {
      console.error(error);
      setMessage("Registration Failed: " + (error.response?.data?.error || "Server Error"));
    }
  };

  return (
    <div style={styles.container}>
      <h2>®️ Register New Employee</h2>
      <div style={styles.webcamBox}>
        <Webcam
            audio={false}
            ref={webcamRef}
            screenshotFormat="image/jpeg"
            width={320}
            height={240}
        />
      </div>
      <input
        type="text"
        placeholder="Enter Full Name"
        value={name}
        onChange={(e) => setName(e.target.value)}
        style={styles.input}
      />
      <input
        type="password"
        placeholder="Admin key"
        autoComplete="off"
        value={adminKey}
        onChange={(e) => setAdminKey(e.target.value)}
        style={styles.input}
      />
      <button onClick={registerUser} style={styles.button}>Register</button>
      <p style={styles.message}>{message}</p>
    </div>
  );
};

// Simple inline styles for quick UI
const styles = {
    container: { display: 'flex', flexDirection: 'column', alignItems: 'center', border: '1px solid #ccc', padding: '20px', borderRadius: '10px' },
    webcamBox: { border: '5px solid #333', borderRadius: '5px', marginBottom: '10px' },
    input: { padding: '10px', margin: '10px', width: '200px' },
    button: { padding: '10px 20px', background: '#007BFF', color: 'white', border: 'none', cursor: 'pointer' },
    message: { marginTop: '10px', fontWeight: 'bold' }
};

export default Register;