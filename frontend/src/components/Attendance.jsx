import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import Webcam from 'react-webcam';

const Attendance = () => {
    const webcamRef = useRef(null);
    const inFlightRef = useRef(false);
    const [status, setStatus] = useState("Scanning...");
    const [lastUser, setLastUser] = useState("");
    const [bgColor, setBgColor] = useState("#f0f0f0"); // Default background

    const checkAttendance = async () => {
        if (inFlightRef.current || !webcamRef.current) return;
        inFlightRef.current = true;

        try {
            const imageSrc = webcamRef.current.getScreenshot();
            if (!imageSrc) return;

            const blob = await (await fetch(imageSrc)).blob();
            const formData = new FormData();
            formData.append('image', blob, 'attendance.jpg');

            const response = await axios.post('http://127.0.0.1:5000/mark_attendance', formData);
            const { status: resultStatus, user } = response.data;

            if (resultStatus === "success") {
                setStatus(`Welcome, ${user}!`);
                setLastUser(user);
                setBgColor("#d4edda"); // Green for success
            } else if (resultStatus === "no_face") {
                setStatus("No face detected");
                setBgColor("#fff3cd"); // Yellow for no face
            } else if (resultStatus === "unknown") {
                setStatus("Unknown Face");
                setBgColor("#f8d7da"); // Red for unknown
            } else if (resultStatus === "spoof") {
                setStatus("Spoof detected");
                setBgColor("#f8d7da"); // Red for spoof
            } else {
                setStatus("Unexpected response");
                setBgColor("#f8d7da");
            }
        } catch (error) {
            console.error("API Error", error);
            setStatus("Recognition service unavailable");
            setBgColor("#f8d7da"); // Red for error
        } finally {
            inFlightRef.current = false;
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