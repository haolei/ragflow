package utils

import (
	"encoding/json"
	"net/http"
)

type Response struct {
	Code    int         `json:"code"`
	Message string      `json:"message"`
	Data    interface{} `json:"data,omitempty"`
}

func JSONResponse(w http.ResponseWriter, code int, message string, data interface{}) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK) // Always 200 OK for successful API calls, code in body differentiates
    if code != 0 {
        // If it's an error, we might want to return a different HTTP status code, 
        // but existing Python API seems to often return 200 with error code in body.
        // We will stick to 200 unless it's a catastrophic failure.
    }

	json.NewEncoder(w).Encode(Response{
		Code:    code,
		Message: message,
		Data:    data,
	})
}

func ErrorResponse(w http.ResponseWriter, code int, message string) {
	JSONResponse(w, code, message, nil)
}
