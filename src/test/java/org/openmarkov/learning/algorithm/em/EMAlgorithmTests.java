/**
 * 
 */
package org.openmarkov.learning.algorithm.em;

import junit.framework.Assert;

import org.junit.Before;
import org.junit.Test;
import org.openmarkov.core.exception.NormalizeNullVectorException;
import org.openmarkov.core.exception.NotEnoughMemoryException;
import org.openmarkov.core.model.network.NodeType;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.learning.core.io.CaseDatabase;

/**
 * @author Iñigo
 *
 * Tests for the Expectation-Maximization algorithm 
 */
public class EMAlgorithmTests
{

    private EMAlgorithm algorithm;    
    /**
     * @throws java.lang.Exception
     */
    @Before
    public void setUp ()
        throws Exception
    {
        int cases [][] ={{0,1, 0}, {1, 0, 0}, {1, 1, 1}};
        ProbNet probNet = new ProbNet();

        Variable C = new Variable("C", "C0", "C1", "C2"); 
        Variable X1 = new Variable("X1", "X10", "X11", "X12"); 
        Variable X2 = new Variable("X2", "X20", "X21", "X22"); 
        Variable X3 = new Variable("X3", "X30", "X31", "X32");
        
        probNet.addVariable (C, NodeType.CHANCE);
        probNet.addVariable (X1, NodeType.CHANCE);
        probNet.addVariable (X2, NodeType.CHANCE);
        probNet.addVariable (X3, NodeType.CHANCE);
        
        probNet.addLink (X1, C, true);
        probNet.addLink (X2, C, true);
        probNet.addLink (X3, C, true);
        

        // Build a dummy probNet to pass the variable list to the CaseDatabase constructor
        ProbNet probNetDB = new ProbNet();
        probNetDB.addVariable (X1, NodeType.CHANCE);
        probNetDB.addVariable (X2, NodeType.CHANCE);
        probNetDB.addVariable (X3, NodeType.CHANCE);
        
        CaseDatabase caseDatabase = new CaseDatabase (probNet, cases);
        
        algorithm = new EMAlgorithm (probNet, caseDatabase, 0.5);
        
    }

    @Test
    public void test () throws NotEnoughMemoryException, NormalizeNullVectorException
    {
        ProbNet learnedNet = algorithm.parametricLearning ();
        Assert.assertNotNull (learnedNet);
        Assert.assertEquals (0, learnedNet.getNumNodes ());
    }
}
