import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import Webcam from 'react-webcam';

const Attendance = () => {
    const webcamRef = useRef(null);
    const [status, setStatus] = useState("Scanning...");
    const [lastUser, setLastUser] = useState("");
    const [bgColor, setBgColor] = useState("#f0f0f0"); // Default background

    const checkAttendance = async () => {
        if (!webcamRef.current) return;

        const imageSrc = webcamRef.current.getScreenshot();
        if (!imageSrc) return;

        const blob = await (await fetch(imageSrc)).blob();
        const formData = new FormData();
        formData.append('image', blob, 'attendance.jpg');

        try {
            const response = await axios.post('http://127.0.0.1:5000/mark_attendance', formData);
            
            if (response.data.status === "success") {
                setStatus(`Welcome, ${response.data.user}!`);
                setLastUser(response.data.user);
                setBgColor("#d4edda"); // Green for success
                
                // Optional: Speak the name (Text-to-Speech)
                // const msg = new SpeechSynthesisUtterance(`Welcome ${response.data.user}`);
                // window.speechSynthesis.speak(msg);
                
            } else {
                setStatus("Unknown Face");
                setBgColor("#f8d7da"); // Red for unknown
            }
        } catch (error) {
            console.error("API Error", error);
        }
    };

    useEffect(() => {
        // Set up the interval loop
        const interval = setInterval(() => {
            checkAttendance();
        }, 3000); // Run every 3 seconds

        return () => clearInterval(interval); // Cleanup on unmount
    }, []);

    return (
        <div style={{...styles.container, backgroundColor: bgColor}}>
            <h2>👁️ Live Attendance System</h2>
            <div style={styles.webcamBox}>
                <Webcam
                    audio={false}
                    ref={webcamRef}
                    screenshotFormat="image/jpeg"
                    width={480}
                    height={360}
                />
            </div>
            <h1>{status}</h1>
            {lastUser && <p>Last Check-in: {lastUser}</p>}
        </div>
    );
};

const styles = {
    container: { display: 'flex', flexDirection: 'column', alignItems: 'center', padding: '20px', height: '100%', transition: 'background-color 0.5s' },
    webcamBox: { border: '5px solid #333', borderRadius: '10px', overflow: 'hidden' }
};

export default Attendance;