// pjrt-cuda-installer installs only the CUDA PJRT plugin binary. CUDA libraries
// are supplied by the base image and should not be downloaded as Python wheels.
package main

import (
	"flag"
	"log"

	"github.com/gomlx/go-xla/installer"
)

func main() {
	version := flag.String("version", "", "JAX CUDA PJRT package version")
	path := flag.String("path", "/usr/local/lib/go-xla/nvidia", "directory for the PJRT plugin")
	flag.Parse()
	if *version == "" {
		log.Fatal("-version is required")
	}
	if _, err := installer.CudaInstallPJRT("cuda13", *version, *path, false, installer.Normal); err != nil {
		log.Fatal(err)
	}
}
