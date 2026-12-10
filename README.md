# Distributed Image Processing Server

A high-performance, Client-Server architecture for parallel image processing, developed for the Network Programming course at FMI. The system applies mathematical matrix transformations to images using numerical approximations of derivatives.

## Architecture & Technologies
- **Network Layer:** Asynchronous I/O using FastAPI and `asyncio` to implement the Reactor Pattern.
- **Parallel Processing:** Utilizes `concurrent.futures.ProcessPoolExecutor` to distribute heavy CPU-bound matrix calculations across multiple CPU cores, effectively bypassing the Python Global Interpreter Lock (GIL).
- **Algorithms:** Built with `NumPy` and `SciPy` for applying Laplace filters, Gaussian blur, and Sobel edge detection.

## Features
- **Non-blocking I/O:** The server remains responsive to new network requests while processing heavy images in the background.
- **Thread-safe & Race-condition free:** Processes isolated memory spaces to prevent shared state issues.
- **Scalability:** Designed to allow performance speedup measurements (Amdahl's law) by testing with N={1, 2, 4, 8} processes.

## Project Structure
- `/server`: Contains the FastAPI application (`main.py`) and the numerical processing logic (`image_math.py`).
- `/tests`: Includes Pytest suites for automated verification of matrix transformations.
- `/client`: (Upcoming) Asynchronous client for submitting image processing requests.
