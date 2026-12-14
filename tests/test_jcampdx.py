""" Tests for the fileio.jcampdx submodule """

import os
import tempfile
import numpy as np
import pytest
import nmrglue as ng
from setup import DATA_DIR


def test_jcampdx1():
    '''JCAMP-DX read: format testset'''
    cases = []

    # these 4 files have exactly the same datapoints
    cases.append("BRUKAFFN.DX")  # 0
    cases.append("BRUKPAC.DX")  # 1
    cases.append("BRUKSQZ.DX")  # 2
    cases.append("TEST32.DX")  # 3

    # the rest have the same data than the first ones but slightly
    # different values probably due to some processing steps
    cases.append("BRUKNTUP.DX")  # 4
    cases.append("BRUKDIF.DX")  # 5
    cases.append("TESTSPEC.DX")  # 6
    cases.append("TESTNTUP.DX")  # 7

    npoints_target = 16384

    # target data values are from the BRUKAFFN.DX file
    # which is most human-readable

    # some values from the beginning:
    target_first20 = [
        2259260, -5242968, -7176216, -1616072,
        10650432, 4373926, -3660824, 2136488,
        8055988, 1757248, 3559312, 1108422,
        -5575546, -233168, -1099612, -4657542,
        -4545530, -1996712, -5429568, -7119772]

    # some values from the middle
    target_7144_7164 = [
        4613558, 9603556, 11823620, 3851634,
        14787192, 17047672, 34585306, 69387092,
        307952794, 542345870, 143662704, 52472738,
        29157730, 12017988, 10142310, -6518692,
        11292386, 4692342, 2839598, 4948336]

    # some values from the end:
    target_last20 = [
        -2731004, 2823836, 1542934, 8096410,
        1143092, -5356388, 4028632, 121858,
        3829486, 5562002, -3851528, 919686,
        1060812, -4446420, -716388, 2080534,
        7145886, 11400102, 5012684, 1505988]

    for i, case in enumerate(cases):

        print(case)

        # read
        casepath = os.path.join(DATA_DIR, "jcampdx", case)
        dic, data = ng.jcampdx.read(casepath)

        # check some dic entries:
        assert "DATATYPE" in dic
        assert "DATA TYPE" not in dic
        assert "END" not in dic
        if "BRUK" in case:
            assert dic["DATATYPE"][0] == "NMR Spectrum"
            assert dic["$SOLVENT"][0] == "<MeOH>"  # single $ is not comment
            assert "Bruker" not in dic
            assert "Bruker NMR JCAMP-DX V1.0" in dic["_comments"]  # comment

        # check data point counts:
        if "NTUP" not in case:  # no ##NPOINTS in NTUPLES format
            npoints_dic = int(dic["NPOINTS"][0])
            assert npoints_dic == npoints_target
            npoints_read = len(data)
        else:  # NTUPLES has both real & imag arrays
            npoints_read = len(data[0])  # R
            assert len(data[1]) == npoints_target  # I
            data = data[0]
        assert npoints_read == npoints_target

        # check data:
        epsilon_e = 1e-9
        epsilon_r = 15000
        for idx in range(20):
            print(target_first20[idx], data[idx])
            if i < 4:  # exactly same data
                assert np.abs(target_first20[idx]-data[idx]) < epsilon_e
            else:  # roughly same data
                assert np.abs(target_first20[idx]-data[idx]) < epsilon_r

        for idx in range(20):
            dslice = data[7144:7164]
            print(target_7144_7164[idx], dslice[idx])
            if i < 4:  # exactly same data
                assert np.abs(target_7144_7164[idx]-dslice[idx]) < epsilon_e
            else:  # roughly same data
                assert np.abs(target_7144_7164[idx]-dslice[idx]) < epsilon_r

        for idx in range(20):
            dslice = data[-20:]
            print(target_last20[idx], dslice[idx])
            if i < 4:  # exactly same data
                assert np.abs(target_last20[idx]-dslice[idx]) < epsilon_e
            else:  # roughly same data
                assert np.abs(target_last20[idx]-dslice[idx]) < epsilon_r

        # check udic:
        udic = ng.jcampdx.guess_udic(dic, data)
        assert np.abs(udic[0]["obs"] - 100.4) < epsilon_e
        assert np.abs(udic[0]["sw"] - 24038.5) < epsilon_e
        assert udic[0]["size"] == npoints_target
        assert udic[0]["label"] == "13C"
        assert udic[0]["time"] is False
        assert udic[0]["freq"] is True
        assert udic[0]["complex"] is False


def test_jcampdx2():
    '''JCAMP-DX read: miscellaneous files '''
    cases = []
    # check the following values from each read:
    # npoints, first, last, freq, sweep
    # note: first and last are raw values from datalines for convenience,
    # i.e. not scaled with YFACTORS
    cases.append(("TESTFID.DX", 16384, 573, -
                 11584, 100.4, (16384-1)/0.6815317))
    cases.append(("bruker1.dx", 16384, -5, -51, 200.13, 4098.3606557377))
    cases.append(("bruker2.dx", 16384, 42, 422, 300.13336767, 6024.096385479))
    cases.append(("bruker3.dx", 16384, 22, -313, 300.13336729, 6024.096385479))
    cases.append(("aug07.dx",
                  4096, -22288, -25148, 400.13200065, 4006.41025641027))
    cases.append(("aug07b.dx",
                  4096, -324909, -205968, 400.13200065, 4006.41025641027))
    cases.append(("aug07c.dx",
                  4096, -322709, -64216, 400.13200065, 4006.41025641027))
    cases.append(("aug07d.dx",
                  4096, -21208, 3029, 400.13200065, 4006.41025641027))
    cases.append(("aug07e.dx",
                  4096, -501497, 79397, 400.13200065, 4006.41025641027))

    epsilon = 1e-9

    for case in cases:
        print(case[0])
        # read
        casepath = os.path.join(DATA_DIR, "jcampdx", case[0])
        dic, rawdata = ng.jcampdx.read(casepath)
        if isinstance(rawdata, list):
            data = rawdata[0]  # for data with both R&I, check only R
        else:
            data = rawdata

        # since first and last are raw values, do yfactor
        # back-scaling here
        is_ntuples = ng.jcampdx.get_is_ntuples(dic)
        if is_ntuples:
            yfactor_r, _yfactor_i = ng.jcampdx.find_yfactors(dic)
            data = data / yfactor_r
        else:
            yfactor = float(dic["YFACTOR"][0])
            data = data / yfactor

        # check data
        assert len(data) == case[1]
        assert np.abs(data[0]-case[2]) < epsilon
        assert np.abs(data[-1]-case[3]) < epsilon

        # check udic
        udic = ng.jcampdx.guess_udic(dic, data)
        assert np.abs(udic[0]["obs"] - case[4]) < epsilon
        assert np.abs(udic[0]["sw"] - case[5]) < epsilon
        if dic["DATATYPE"][0] == "NMR FID":
            assert udic[0]["time"] is True
            assert udic[0]["freq"] is False
            assert udic[0]["complex"] is False
            assert len(rawdata) == 2  # [R,I]
            # FID: merge raw arrays and assert changes
            data = ng.jcampdx.get_complex_array(rawdata)
            assert len(data) == case[1]
            udic = ng.jcampdx.guess_udic(dic, data)
            assert udic[0]["complex"] is True
        else:
            assert udic[0]["time"] is False
            assert udic[0]["freq"] is True
            assert udic[0]["complex"] is False


def test_jcampdx_dicstructure():
    '''JCAMP-DX read: ensure correct dic structure '''

    casepath = os.path.join(DATA_DIR, "jcampdx", "dicstructure.jdx")
    dic, data = ng.jcampdx.read(casepath)

    # check data
    assert len(data) == 8
    assert data[-1] == 8.0

    # check dic:
    assert dic["DATATYPE"][0] == "NMR SPECTRUM"
    assert dic[".OBSERVENUCLEUS"][0] == "^1H"
    assert "_datatype_LINK" in dic
    assert "_datatype_NMRPEAKTABLE" in dic
    assert "_datatype_NMRSPECTRUM" not in dic
    assert "_datatype_NA" in dic
    assert len(dic["_datatype_LINK"]) == 2
    assert len(dic["_datatype_NMRPEAKTABLE"]) == 1
    assert len(dic["_datatype_NA"]) == 1
    assert dic["_datatype_LINK"][0]["DUMMYENTRY"][0] == "1.0"
    assert dic["_datatype_LINK"][1]["DUMMYENTRY"][0] == "2.0"
    assert dic["_datatype_NMRPEAKTABLE"][0]["DUMMYENTRY"][0] == "3.0"
    assert dic["_datatype_NA"][0]["DUMMYENTRY"][0] == "4.0"
    assert dic["_datatype_NA"][0]["_comments"][0] == "comment line"
    assert dic["_datatype_NA"][0]["_comments"][1] == "another comment"


def test_jcampdx_dicstructure2():
    '''JCAMP-DX read: ensure correct dic structure
    (nested LINKs, multiple spectra)'''

    casepath = os.path.join(DATA_DIR, "jcampdx", "dicstructure2.jdx")
    dic, data = ng.jcampdx.read(casepath)

    # check data
    assert len(data) == 8
    assert data[-1] == 8.0

    # check dic:
    assert dic["DATATYPE"][0] == "NMR SPECTRUM"
    assert dic[".OBSERVENUCLEUS"][0] == "^1H"
    assert "_datatype_LINK" in dic
    assert "_datatype_NMRSPECTRUM" in dic
    assert len(dic["_datatype_LINK"]) == 2
    assert dic["_datatype_LINK"][0]["DUMMYENTRY"][0] == "INNER LINK"
    assert dic["_datatype_LINK"][1]["DUMMYENTRY"][0] == "OUTER LINK"

    # another spectrum is read to sub-dict, we must parse data for it separately
    dic2 = dic["_datatype_NMRSPECTRUM"][0]
    data2 = ng.jcampdx.getdataarray(dic2)

    # check data
    assert len(data2) == 8
    assert data2[-1] == 1.0


def test_jcampdx_read_err_param():
    # Test reading with read_err custom parameters
    content_bad = (
        "##TITLE=Test Bad UTF8\n"
        "##JCAMPDX=5.0\n"
        "##DATATYPE=NMR SPECTRUM\n"
        "##$BAD=\xff\xfe\xfd\n"
        "##END=\n"
    )

    import pytest

    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(content_bad.encode('latin1'))

        # Test default (read_err=None, fallback to replace) does not crash
        dic, data = ng.jcampdx.read(path)
        subdic = dic["_datatype_NMRSPECTRUM"][0]
        assert "\ufffd" in subdic["$BAD"][0]

        # Test read_err='ignore' does not crash and drops the bad characters
        dic2, data2 = ng.jcampdx.read(path, read_err='ignore')
        subdic2 = dic2["_datatype_NMRSPECTRUM"][0]
        assert "$BAD" not in subdic2

        # Test read_err='strict' raises UnicodeDecodeError
        with pytest.raises(UnicodeDecodeError):
            ng.jcampdx.read(path, read_err='strict')
    finally:
        os.remove(path)


def test_jcampdx_show_all_data():
    # Test NTUPLES with show_all_data=True
    content_ntup = (
        "##TITLE=Test NTUPLES\n"
        "##JCAMPDX=5.0\n"
        "##DATATYPE=NMR SPECTRUM\n"
        "##DATA CLASS=NTUPLES\n"
        "##NUM DIM=1\n"
        "##SYMBOL=X, R, I\n"
        "##VARNAME=FREQUENCY, REAL, IMAGINARY\n"
        "##VARTYPE=RANDOM, DEPENDENT, DEPENDENT\n"
        "##VARFORM=(X++(R..R))\n"
        "##FACTOR=1, 2.5, 5.0\n"
        "##PAGE=N=1\n"
        "##DATA TABLE=(X++(R..R)), R\n"
        "1.0 10 20 30\n"
        "##PAGE=N=2\n"
        "##DATA TABLE=(X++(I..I)), I\n"
        "1.0 100 200 300\n"
        "##END=\n"
    )

    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(content_ntup)

        # Test normal read (returns only first real & imaginary arrays)
        dic, data = ng.jcampdx.read(path, show_all_data=False)
        assert len(data) == 2
        # YFACTOR applied: R factor=2.5, I factor=5.0
        assert np.allclose(data[0], [25.0, 50.0, 75.0])
        assert np.allclose(data[1], [500.0, 1000.0, 1500.0])

        # Test show_all_data=True (returns {'real': [...], 'imaginary': [...]})
        dic, data_all = ng.jcampdx.read(path, show_all_data=True)
        assert isinstance(data_all, dict)
        assert 'real' in data_all
        assert 'imaginary' in data_all
        assert len(data_all['real']) == 1
        assert len(data_all['imaginary']) == 1
        assert np.allclose(data_all['real'][0], [25.0, 50.0, 75.0])
        assert np.allclose(data_all['imaginary'][0], [500.0, 1000.0, 1500.0])

        # size comes from a page, not from the dict's two keys, which a
        # two-point spectrum would have hidden
        udic = ng.jcampdx.guess_udic(dic, data_all)
        assert udic[0]["size"] == 3
    finally:
        os.remove(path)


# NTUPLES data whose dependent variable is declared as something other
# than R/I, as written by JEOL/MestReNova and Bruker for 2D spectra: the
# variable list is (F1, F2, Y) and every page is an (F2++(Y..Y)) table.
_NTUPLES_Y_TEMPLATE = (
    "##TITLE=Test NTUPLES with Y symbol\n"
    "##JCAMPDX=6.0\n"
    "##DATATYPE=NMR SPECTRUM\n"
    "##DATA CLASS=NTUPLES\n"
    "##NUM DIM=2\n"
    "##NTUPLES=NMR SPECTRUM\n"
    "##VAR_NAME=FREQUENCY1, FREQUENCY2, SPECTRUM\n"
    "##SYMBOL=F1, F2, Y\n"
    "##VAR_TYPE=INDEPENDENT, INDEPENDENT, DEPENDENT\n"
    "##VAR_FORM=AFFN, AFFN, ASDF\n"
    "%s"
    "##PAGE=F1=1\n"
    "##DATA TABLE=(F2++(Y..Y)), PROFILE\n"
    "1.0 10 20\n"
    "##PAGE=F1=2\n"
    "##DATA TABLE=(F2++(Y..Y)), PROFILE\n"
    "1.0 30 40\n"
    "##END=\n"
)


def _write_jcamp(content):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w') as f:
        f.write(content)
    return path


def test_jcampdx_ntuples_symbol_factor():
    '''NTUPLES FACTOR is picked by the table's own dependent symbol'''
    # Y is the third entry of SYMBOL, so its factor is the third of FACTOR
    path = _write_jcamp(_NTUPLES_Y_TEMPLATE % "##FACTOR=1, 1, 2.0\n")
    try:
        # all pages, each scaled by Y's factor and not by F1's or F2's
        _, data_all = ng.jcampdx.read(path, show_all_data=True)
        assert isinstance(data_all, dict)
        assert len(data_all['real']) == 2
        assert data_all['imaginary'] == []
        assert np.allclose(data_all['real'][0], [20.0, 40.0])
        assert np.allclose(data_all['real'][1], [60.0, 80.0])

        # the single-array form is scaled identically
        _, data = ng.jcampdx.read(path, show_all_data=False)
        assert np.allclose(data, [20.0, 40.0])
    finally:
        os.remove(path)


def test_jcampdx_ntuples_symbol_factor_case():
    '''NTUPLES FACTOR symbols are matched case-insensitively'''
    content = (_NTUPLES_Y_TEMPLATE % "##FACTOR=1, 1, 2.0\n").replace(
        "(F2++(Y..Y))", "(f2++(y..y))")
    path = _write_jcamp(content)
    try:
        _, data_all = ng.jcampdx.read(path, show_all_data=True)
        assert np.allclose(data_all['real'][0], [20.0, 40.0])
    finally:
        os.remove(path)


def test_jcampdx_ntuples_symbol_factor_missing():
    '''NTUPLES data is left unscaled, with a warning, if its FACTOR is absent'''
    # FACTOR declares only the two independent variables, so Y has none
    path = _write_jcamp(_NTUPLES_Y_TEMPLATE % "##FACTOR=1, 1\n")
    try:
        with pytest.warns(UserWarning, match="no FACTOR found for symbol Y"):
            _, data_all = ng.jcampdx.read(path, show_all_data=True)
        assert np.allclose(data_all['real'][0], [10.0, 20.0])
        assert np.allclose(data_all['real'][1], [30.0, 40.0])
    finally:
        os.remove(path)


# a two dimensional spectrum, stored the way JEOL, MestReNova and Bruker
# write them: DATATYPE nD NMR SPECTRUM, one (F2++(Y..Y)) page per F1 value
_ND_SPECTRUM = (
    "##TITLE=Test nD NTUPLES\n"
    "##JCAMPDX=6.0\n"
    "##DATATYPE=nD NMR SPECTRUM\n"
    "##DATA CLASS=NTUPLES\n"
    "##NUM DIM=2\n"
    "##.OBSERVE FREQUENCY=100.0\n"
    "##.OBSERVE NUCLEUS=^1H\n"
    "##NTUPLES=nD NMR SPECTRUM\n"
    "##VAR_NAME=FREQUENCY1, FREQUENCY2, SPECTRUM\n"
    "##SYMBOL=F1, F2, Y\n"
    "##VAR_TYPE=INDEPENDENT, INDEPENDENT, DEPENDENT\n"
    "##VAR_FORM=AFFN, AFFN, ASDF\n"
    "##UNITS=HZ, HZ, ARBITRARY UNITS\n"
    "##FIRST=500, 400, 10\n"
    "##LAST=100, 200, 40\n"
    "##FACTOR=1, 1, 2.0\n"
    "##PAGE=F1=500\n"
    "##DATA TABLE=(F2++(Y..Y)), PROFILE\n"
    "1.0 10 20\n"
    "##PAGE=F1=100\n"
    "##DATA TABLE=(F2++(Y..Y)), PROFILE\n"
    "1.0 30 40\n"
    "##END=\n"
)


def test_jcampdx_read_nd_spectrum():
    '''JCAMP-DX read: nD NMR SPECTRUM sections are found and scaled'''
    path = _write_jcamp(_ND_SPECTRUM)
    try:
        dic, data_all = ng.jcampdx.read(path, show_all_data=True)

        # every page is present, and scaled by Y's factor
        assert len(data_all['real']) == 2
        assert np.allclose(data_all['real'][0], [20.0, 40.0])
        assert np.allclose(data_all['real'][1], [60.0, 80.0])

        # the section's parameters were promoted, as for any other datatype
        assert dic["DATATYPE"][0] == "nD NMR SPECTRUM"

        # the udic describes the direct dimension: F2 is the abscissa of each
        # page, so the sweep comes from F2's FIRST and LAST and not F1's
        with pytest.warns(UserWarning, match="direct dimension only"):
            udic = ng.jcampdx.guess_udic(dic, data_all)
        assert udic[0]["size"] == 2
        assert udic[0]["sw"] == 200.0
        assert udic[0]["obs"] == 100.0
        assert udic[0]["label"] == "1H"
    finally:
        os.remove(path)


def test_jcampdx_prefers_1d_over_nd():
    '''JCAMP-DX read: a 1D section wins over an nD one in the same file'''
    # LINK file holding both, as Bruker and MestReNova write for 2D datasets
    content = (
        "##TITLE=Both\n"
        "##JCAMPDX=6.0\n"
        "##DATATYPE=LINK\n"
        "##BLOCKS=2\n"
        + _ND_SPECTRUM +
        "##TITLE=The 1D part\n"
        "##JCAMPDX=5.0\n"
        "##DATATYPE=NMR SPECTRUM\n"
        "##DATA CLASS=XYDATA\n"
        "##FIRSTX=1\n"
        "##LASTX=2\n"
        "##XUNITS=HZ\n"
        "##YFACTOR=1\n"
        "##XYDATA=(X++(Y..Y))\n"
        "1.0 7 8\n"
        "##END=\n"
        "##END=\n"
    )
    path = _write_jcamp(content)
    try:
        # the nD section is listed first but must not win, so that files which
        # already returned their 1D spectrum keep returning it
        dic, data = ng.jcampdx.read(path)
        assert np.allclose(data, [7.0, 8.0])
        assert dic["DATATYPE"][0] == "NMR SPECTRUM"
        # the nD section is still reachable from the dic
        assert "_datatype_NDNMRSPECTRUM" in dic
    finally:
        os.remove(path)


def test_jcampdx_inline_comment_preserves_data_line(tmp_path):
    path = tmp_path / "inline-comment.jdx"
    path.write_text(
        "##TITLE= Inline comment\n"
        "##DATA TYPE= NMR SPECTRUM\n"
        "##XYDATA= (X++(Y..Y))\n"
        "0 1 2$$ comment\n"
        "2 3 4\n"
        "##END=\n",
        encoding="ascii",
    )

    _, data = ng.jcampdx.read(path)
    np.testing.assert_array_equal(data, [1, 2, 3, 4])


def test_jcampdx_parsing_improvements():
    # 1. Test coordinate format (XY..XY)
    content_xy = (
        "##TITLE=Test XY\n"
        "##JCAMPDX=5.0\n"
        "##DATATYPE=NMR SPECTRUM\n"
        "##DATA CLASS=XYDATA\n"
        "##XYDATA=(X..XY)\n"
        "1.0, 10.0; 2.0, 20.0; 3.0, 30.0\n"
        "##END=\n"
    )

    # 2. Test PEAKTABLE and XYPOINTS
    content_peakt = (
        "##TITLE=Test PEAKTABLE\n"
        "##JCAMPDX=5.0\n"
        "##DATATYPE=NMR SPECTRUM\n"
        "##PEAKTABLE=(XY..XY)\n"
        "1.0, 100.0\n"
        "2.0, 200.0\n"
        "##END=\n"
    )

    content_xypoints = (
        "##TITLE=Test XYPOINTS\n"
        "##JCAMPDX=5.0\n"
        "##DATATYPE=NMR SPECTRUM\n"
        "##XYPOINTS=(XY..XY)\n"
        "1.5, 150.0\n"
        "2.5, 250.0\n"
        "##END=\n"
    )

    # 3. Test integer (XY..XY) pairs, as in mass spectra peak tables
    content_comma = (
        "##TITLE=Test Integer Pairs\n"
        "##JCAMPDX=5.0\n"
        "##DATATYPE=NMR SPECTRUM\n"
        "##XYPOINTS=(XY..XY)\n"
        "15,420 16,1201\n"
        "26,300 27,3073\n"
        "##END=\n"
    )

    # 4. Test scientific notation in XY pairs
    content_sci = (
        "##TITLE=Test Scientific\n"
        "##JCAMPDX=5.0\n"
        "##DATATYPE=NMR SPECTRUM\n"
        "##XYPOINTS=(XY..XY)\n"
        "1.5e3, 2.0E-1\n"
        "##END=\n"
    )

    fd, path = tempfile.mkstemp()
    try:
        # Test XY coordinate parsing
        with os.fdopen(fd, 'w') as f:
            f.write(content_xy)
        dic, data = ng.jcampdx.read(path)
        assert data.shape == (1, 3, 2)
        assert np.allclose(data[0], [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])

        # Test PEAKTABLE
        fd2, path2 = tempfile.mkstemp()
        with os.fdopen(fd2, 'w') as f:
            f.write(content_peakt)
        dic, data = ng.jcampdx.read(path2)
        assert data.shape == (1, 2, 2)
        assert np.allclose(data[0], [[1.0, 100.0], [2.0, 200.0]])
        os.remove(path2)

        # Test XYPOINTS
        fd3, path3 = tempfile.mkstemp()
        with os.fdopen(fd3, 'w') as f:
            f.write(content_xypoints)
        dic, data = ng.jcampdx.read(path3)
        assert data.shape == (1, 2, 2)
        assert np.allclose(data[0], [[1.5, 150.0], [2.5, 250.0]])
        os.remove(path3)

        # Test integer pairs are not merged into decimals
        fd4, path4 = tempfile.mkstemp()
        with os.fdopen(fd4, 'w') as f:
            f.write(content_comma)
        dic, data = ng.jcampdx.read(path4)
        assert data.shape == (1, 4, 2)
        assert np.allclose(
            data[0], [[15, 420], [16, 1201], [26, 300], [27, 3073]])
        os.remove(path4)

        # Test scientific notation
        fd5, path5 = tempfile.mkstemp()
        with os.fdopen(fd5, 'w') as f:
            f.write(content_sci)
        dic, data = ng.jcampdx.read(path5)
        assert data.shape == (1, 1, 2)
        assert np.allclose(data[0], [[1500.0, 0.2]])
        os.remove(path5)
    finally:
        os.remove(path)


def test_jcampdx_xy_pairs_indented_and_signed():
    '''JCAMP-DX read: (XY..XY) pairs with leading whitespace or signs'''
    cases = [
        # indented, one pair per line, as some MS writers emit
        (" 120.5, 4521\n 120.75, 4533\n",
         [[120.5, 4521.0], [120.75, 4533.0]]),
        # indented, several pairs per line
        (" 27, 1248 28, 2067\n 29, 5538\n",
         [[27.0, 1248.0], [28.0, 2067.0], [29.0, 5538.0]]),
        # a signed first value, as for cyclic voltammetry potentials
        ("-1.5, 20\n-1.4, -21\n", [[-1.5, 20.0], [-1.4, -21.0]]),
    ]
    for lines, expected in cases:
        fd, path = tempfile.mkstemp()
        try:
            with os.fdopen(fd, 'w') as f:
                f.write("##TITLE=Test\n##JCAMPDX=5.0\n"
                        "##DATATYPE=NMR SPECTRUM\n##DATA CLASS=XYDATA\n"
                        "##XYDATA=(XY..XY)\n" + lines + "##END=\n")
            dic, data = ng.jcampdx.read(path)
            assert data.shape == (1, len(expected), 2)
            assert np.allclose(data[0], expected)
        finally:
            os.remove(path)


def test_jcampdx_empty_table():
    '''JCAMP-DX read: a table with no values gives no data, not an error'''
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write("##TITLE=Test\n##JCAMPDX=5.0\n"
                    "##DATATYPE=NMR SPECTRUM\n##DATA CLASS=PEAKTABLE\n"
                    "##NPOINTS=0\n##PEAKTABLE=(XY..XY)\n##END=\n")
        dic, data = ng.jcampdx.read(path)
        assert data is None
    finally:
        os.remove(path)


def test_jcampdx_xy_pairs_factors():
    '''JCAMP-DX read: XFACTOR scales X and YFACTOR scales Y of (XY..XY) pairs'''
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write("##TITLE=Test\n##JCAMPDX=5.0\n##DATATYPE=NMR SPECTRUM\n"
                    "##XFACTOR=10\n##YFACTOR=2\n"
                    "##XYDATA=(XY..XY)\n1, 5\n2, 6\n##END=\n")
        dic, data = ng.jcampdx.read(path)
        assert np.allclose(data[0], [[10.0, 10.0], [20.0, 12.0]])
    finally:
        os.remove(path)


def _read_peaktable(header, lines):
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write("##TITLE=Test\n##JCAMPDX=5.01\n"
                    "##DATATYPE=NMR SPECTRUM\n##DATA CLASS=PEAKTABLE\n"
                    "##PEAKTABLE=" + header + "\n" + lines + "##END=\n")
        return ng.jcampdx.read(path)[1]
    finally:
        os.remove(path)


def test_jcampdx_xy_leading_decimal_point():
    '''JCAMP-DX read: (XY..XY) values written without a leading zero'''
    data = _read_peaktable("(XY..XY)", ".5,3 .75,-.25\n-.5,1E2\n")
    assert data.shape == (1, 3, 2)
    assert np.allclose(data[0], [[0.5, 3.0], [0.75, -0.25], [-0.5, 100.0]])


def test_jcampdx_xyw_and_xym_tables():
    '''JCAMP-DX read: (XYW..XYW) and (XYM..XYM) peak tables'''
    # one triplet per line, as peak-picking software exports it
    data = _read_peaktable("(XYW..XYW)",
                           "-4.25,1.5,0.25\n0.75,1.75,0.003\n")
    assert data.shape == (1, 2, 3)
    assert np.allclose(data[0], [[-4.25, 1.5, 0.25], [0.75, 1.75, 0.003]])

    # triplets separated by commas alone are not paired across tuples
    data = _read_peaktable("(XYW..XYW)", "15,420,1,16,1201,2\n")
    assert np.allclose(data[0], [[15, 420, 1], [16, 1201, 2]])

    # the multiplicity is text, kept in the third column of an object array
    data = _read_peaktable("(XYM .. XYM)", "1,2,S; 4,5,D\n")
    assert data.shape == (1, 2, 3)
    assert data.dtype == object
    assert np.allclose(data[0, :, :2].astype(float), [[1, 2], [4, 5]])
    assert list(data[0, :, 2]) == ["S", "D"]

    # "?" marks an unavailable value and becomes NaN; the table still parses
    data = _read_peaktable("(XYW .. XYW)", "1,2,?; 4,5,0.25\n")
    assert data.shape == (1, 2, 3)
    assert data.dtype == np.float64
    assert np.allclose(data[0], [[1, 2, np.nan], [4, 5, 0.25]],
                       equal_nan=True)

    # semicolon-separated pairs, with one ending the line
    data = _read_peaktable("(XY..XY)", "12.5,300.0;13.5,410.0;\n")
    assert np.allclose(data[0], [[12.5, 300], [13.5, 410]])

    # a line that does not hold whole tuples is refused, not re-paired
    with pytest.warns(UserWarning, match="whole tuples"):
        data = _read_peaktable("(XYW..XYW)", "15,420,1 16,1201\n")
    assert data is None


def test_jcampdx_comma_separated_affn():
    '''JCAMP-DX read: AFFN separated by commas is not a coordinate list'''
    for header in ("(X++(Y..Y))", "(X++(R..R))", "(F2++(Y..Y))"):
        data, _ = ng.jcampdx._parse_data(
            header + "\n0, 1, 2, 3\n3, 4, 5, 6")
        assert np.allclose(data, [1, 2, 3, 4, 5, 6])


def test_jcampdx_xypoints_before_peaktable():
    '''JCAMP-DX read: a block with XYPOINTS and PEAKTABLE gives XYPOINTS'''
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write("##TITLE=Test\n##JCAMPDX=5.01\n"
                    "##DATATYPE=NMR SPECTRUM\n"
                    "##XYPOINTS=(XY..XY)\n1.0,10 2.0,20 3.0,30\n"
                    "##PEAKTABLE=(XY..XY)\n2.0,20\n##END=\n")
        dic, data = ng.jcampdx.read(path)
        assert data.shape == (1, 3, 2)
    finally:
        os.remove(path)


def test_jcampdx_xy_tuples_affn_separators():
    '''JCAMP-DX read: coordinate lists follow AFFN separator rules'''
    # X and Y separated by a blank, one pair per line
    data = _read_peaktable("(XY..XY)", "-1 0\n-0.5 2.5\n0 4\n")
    assert np.allclose(data[0], [[-1, 0], [-0.5, 2.5], [0, 4]])

    # several blank-separated pairs on a line
    data = _read_peaktable("(XY..XY)", "1 10 2 20\n3 30\n")
    assert np.allclose(data[0], [[1, 10], [2, 20], [3, 30]])

    # a tuple continued on the next line
    data = _read_peaktable("(XYW..XYW)", "1,10,\n0.5 2,20,0.25\n")
    assert np.allclose(data[0], [[1, 10, 0.5], [2, 20, 0.25]])

    # a semicolon may only close a tuple
    with pytest.warns(UserWarning, match="semicolon falls inside a tuple"):
        data = _read_peaktable("(XYW..XYW)", "1,10;0.5\n")
    assert data is None


_LINK_FILE = (
    "##TITLE=Linked\n"
    "##JCAMP-DX=5.01\n"
    "##DATA TYPE=LINK\n"
    "##BLOCKS=2\n"
    "##TITLE=Spectrum\n"
    "##JCAMP-DX=5.01\n"
    "##DATA TYPE=INFRARED SPECTRUM\n"
    "##BLOCK_ID=1\n"
    "##FIRSTX=1\n"
    "##LASTX=3\n"
    "##YFACTOR=1\n"
    "##XYDATA=(X++(Y..Y))\n"
    "1 10 20 30\n"
    "##END=\n"
    "##TITLE=Peaks\n"
    "##JCAMP-DX=5.01\n"
    "##DATA TYPE=PEAK TABLE\n"
    "##BLOCK_ID=2\n"
    "##PEAK TABLE=(XY..XY)\n"
    "2, 20\n"
    "##END=\n"
    "##END=\n"
)


def test_jcampdx_read_blocks():
    '''JCAMP-DX read_blocks: every block, in the order it begins'''
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(_LINK_FILE)
        blocks = ng.jcampdx.read_blocks(path)

        # the LINK block begins first, although it ends last
        assert [b["TITLE"][0] for b in blocks] == ["Linked", "Spectrum", "Peaks"]
        assert [b["_parent"] for b in blocks] == [None, 0, 0]
        assert blocks[1]["DATATYPE"] == ["INFRARED SPECTRUM"]

        # data stays unparsed, and parses with getdataarray
        assert "XYDATA" in blocks[1]
        assert np.allclose(ng.jcampdx.getdataarray(blocks[1]), [10, 20, 30])

        # read() is unchanged: it finds no NMR block in this file
        dic, data = ng.jcampdx.read(path)
        assert data is None
        assert "_datatype_INFRAREDSPECTRUM" in dic
    finally:
        os.remove(path)


def test_jcampdx_read_blocks_read_err():
    '''JCAMP-DX read_blocks: read_err is passed to the decoder'''
    import pytest
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(b"##TITLE=T\n##DATA TYPE=NMR SPECTRUM\n##$BAD=\xff\n##END=\n")
        assert "$BAD" not in ng.jcampdx.read_blocks(path, read_err='ignore')[0]
        with pytest.raises(UnicodeDecodeError):
            ng.jcampdx.read_blocks(path, read_err='strict')
    finally:
        os.remove(path)


_NTUPLES_LINK_FILE = (
    "##TITLE=Linked\n"
    "##JCAMP-DX=6.0\n"
    "##DATA TYPE=LINK\n"
    "##BLOCKS=2\n"
    "##TITLE=FID\n"
    "##JCAMP-DX=6.0\n"
    "##DATA TYPE=NMR FID\n"
    "##DATA CLASS=NTUPLES\n"
    "##NTUPLES=NMR FID\n"
    "##VAR_NAME=TIME,FID/REAL\n"
    "##SYMBOL=X,R\n"
    "##FACTOR=1,1\n"
    "##PAGE=N=1\n"
    "##DATA TABLE=(X++(R..R)),XYDATA\n"
    "0 1 2 3\n"
    "##END NTUPLES=NMR FID\n"
    "##END=\n"
    "##TITLE=Spectrum\n"
    "##JCAMP-DX=6.0\n"
    "##DATA TYPE=NMR SPECTRUM\n"
    "##DATA CLASS=XYDATA\n"
    "##XYDATA=(X++(Y..Y))\n"
    "0 4 5 6\n"
    "##$INTEGRALS=(X Y)\n"
    "##END=\n"
    "##END=\n"
)


def test_jcampdx_read_blocks_end_ntuples():
    '''JCAMP-DX read_blocks: ##END NTUPLES= does not close the block'''
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(_NTUPLES_LINK_FILE.replace(
                "##END=\n##TITLE=Spectrum",
                "##$PROCESSED=yes\n##END=\n##TITLE=Spectrum"))
        blocks = ng.jcampdx.read_blocks(path)
        # both blocks stay inside the LINK block
        assert [b["_parent"] for b in blocks] == [None, 0, 0]
        # a label after ##END NTUPLES= belongs to the block it is in
        assert blocks[1]["$PROCESSED"] == ["yes"]
        assert "$PROCESSED" not in blocks[0]
        assert "ENDNTUPLES" not in blocks[1]
        assert blocks[2]["$INTEGRALS"] == ["(X Y)"]
    finally:
        os.remove(path)
