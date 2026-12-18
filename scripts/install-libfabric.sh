#!/bin/sh

set -e
set -x

CI_ROOT="$1"

if [ ! -d "$CI_ROOT/libfabric" ]; then
	cd $CI_ROOT
	#git clone --depth 10 https://github.com/ofiwg/libfabric.git libfabric-source
	git clone -b 'v1.5.1' --depth 10 https://github.com/ofiwg/libfabric.git libfabric-source
	cd libfabric-source
	./autogen.sh
	./configure --prefix=$CI_ROOT/libfabric
	make
	make install
	export FI_LOG_LEVEL=error
else
	echo "OFI/libfabric installed..."
	find $CI_ROOT -name "fi.h"
fi
