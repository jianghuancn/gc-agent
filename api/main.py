from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from typing import Dict, Any
import tempfile
import os

from agents.ingest import ingest_agent
from agents.analyze import analyze_agent
from agents.report import report_agent


app = FastAPI(
    title="Document Processing Pipeline API",
    description="Multi-agent document processing with Vertex AI Agent Engine",
    version="0.1.0",
)


@app.get("/health")
async def health_check() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/api/process")
async def process_document(file: UploadFile = File(...)) -> JSONResponse:
    """Process a document through the multi-agent pipeline.

    This endpoint:
    1. Saves the uploaded file temporarily
    2. Calls ingest_agent to extract text
    3. Calls analyze_agent to generate embeddings
    4. Calls report_agent to extract structured data
    5. Returns combined results

    Args:
        file: Uploaded document file

    Returns:
        Combined results from all three agents
    """
    # Create temporary file
    temp_path = None
    try:
        # Save uploaded file to temporary location
        suffix = os.path.splitext(file.filename or "")[1] or ".txt"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_path = temp_file.name

        # Step 1: Ingest - extract text
        ingest_result = ingest_agent(temp_path)

        if ingest_result["status"] != "success":
            raise HTTPException(
                status_code=400,
                detail=f"Ingest failed: {ingest_result.get('error', 'Unknown error')}"
            )

        # Step 2: Analyze - generate embeddings
        analyze_result = analyze_agent(ingest_result)

        if analyze_result["status"] != "success":
            raise HTTPException(
                status_code=500,
                detail=f"Analyze failed: {analyze_result.get('error', 'Unknown error')}"
            )

        # Step 3: Report - structured extraction
        report_result = report_agent(ingest_result)

        if report_result["status"] != "success":
            raise HTTPException(
                status_code=500,
                detail=f"Report failed: {report_result.get('error', 'Unknown error')}"
            )

        # Combine results
        return JSONResponse(content={
            "status": "success",
            "ingest": ingest_result,
            "analyze": analyze_result,
            "report": report_result,
        })

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Processing failed: {str(e)}"
        )
    finally:
        # Clean up temporary file
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception:
                pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
